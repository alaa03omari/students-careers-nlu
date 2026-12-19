import json
import hashlib
import builtins
import io
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.data.generation.config import (
    COMPARISON_LANGUAGE_COUNTS,
    DRAFTS_PATH,
    INTENTS,
    SPLIT_COUNTS,
)
from src.data.test_curation.schemas import (
    ReviewStatus,
    TestCandidate,
    TestReview,
)
from src.data.test_curation.workflow import (
    compute_candidate_sha256,
    curate_protected_test,
    verify_published_test,
)
from src.data.test_curation.manual import add_candidate, author_batch, import_batch, review_candidate, _load
from src.data.validate_drafts import LanguageType


def build_candidate(
    candidate_id,
    intent="ask_salary",
    language="english",
    comparison_type=None,
    text="A B",
    slots=None,
):
    candidate = TestCandidate(
        candidate_id=candidate_id,
        target_intent=intent,
        target_language=language,
        target_comparison_type=comparison_type,
        text=text,
        slots=[
            {"name": name, "value": value}
            for name, value in (slots or [])
        ],
        author="author",
        created_at=datetime.now(timezone.utc),
        source="manual",
        human_authored=True,
        candidate_sha256="0" * 64,
    )
    return candidate.model_copy(
        update={
            "candidate_sha256": compute_candidate_sha256(candidate)
        }
    )


def build_review(candidate, status=ReviewStatus.APPROVED):
    return TestReview(
        review_id=f"review-{candidate.candidate_id}",
        candidate_id=candidate.candidate_id,
        candidate_sha256=candidate.candidate_sha256,
        reviewer="reviewer",
        reviewed_at=datetime.now(timezone.utc),
        status=status,
        independent_review=True,
    )


def write_jsonl(path, records):
    path.write_text(
        "\n".join(
            json.dumps(
                record.model_dump(mode="json"),
                ensure_ascii=False,
            )
            for record in records
        )
        + ("\n" if records else ""),
        encoding="utf-8",
    )


def write_authoring_template(path):
    entries = []
    for candidate_id, intent, language in (
        ("test-001", "ask_salary", "english"),
        ("test-002", "ask_scholarship", "formal_arabic"),
    ):
        entries.append({
            "candidate": {
                "candidate_id": candidate_id,
                "target_intent": intent,
                "target_language": language,
                "target_comparison_type": None,
                "text": "",
                "slots": [],
                "author": "",
                "created_at": "",
                "source": "",
                "human_authored": False,
            },
            "review": None,
        })
    path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )


def comparison_slots(comparison_type, index):
    first = f"A{index}"
    second = f"B{index}"
    mappings = {
        "major_major": [
            ("major", first),
            ("major", second),
        ],
        "job_job": [
            ("job_title", first),
            ("job_title", second),
        ],
        "major_job": [
            ("major", first),
            ("job_title", second),
        ],
        "industry_industry": [
            ("industry", first),
            ("industry", second),
        ],
        "industry_job": [
            ("industry", first),
            ("job_title", second),
        ],
        "industry_major": [
            ("industry", first),
            ("major", second),
        ],
    }
    return mappings[comparison_type], first, second


class ProtectedTestWorkflowTests(unittest.TestCase):
    def run_workflow(
        self,
        candidates,
        reviews,
        approved_records=None,
        preexisting_protected=None,
    ):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        candidates_path = root / "candidates.jsonl"
        reviews_path = root / "reviews.jsonl"
        protected_path = root / "protected.jsonl"
        manifest_path = root / "manifest.json"
        approved_path = root / "approved.jsonl"

        write_jsonl(candidates_path, candidates)
        write_jsonl(reviews_path, reviews)
        if preexisting_protected is not None:
            protected_path.write_text(
                "\n".join(
                    json.dumps(record, ensure_ascii=False)
                    for record in preexisting_protected
                )
                + "\n",
                encoding="utf-8",
            )
        approved_path.write_text(
            "\n".join(
                json.dumps(record, ensure_ascii=False)
                for record in (approved_records or [])
            )
            + ("\n" if approved_records else ""),
            encoding="utf-8",
        )
        manifest = curate_protected_test(
            candidates_path=candidates_path,
            reviews_path=reviews_path,
            protected_test_path=protected_path,
            manifest_path=manifest_path,
            approved_path=approved_path,
            publish=True,
        )

        protected_records = []
        if protected_path.exists():
            protected_records = [
                json.loads(line)
                for line in protected_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]

        temporary.cleanup()
        return manifest, protected_records

    def test_only_approved_reviews_are_promoted_with_exact_offsets(self):
        approved = build_candidate(
            "approved",
            text="A B",
            slots=[("job_title", "A")],
        )
        pending = build_candidate(
            "pending",
            text="C D",
            slots=[("job_title", "C")],
        )

        manifest, protected = self.run_workflow(
            [approved, pending],
            [
                build_review(approved),
                build_review(pending, ReviewStatus.PENDING),
            ],
            preexisting_protected=[
                {
                    "id": "stale",
                    "text": "stale",
                    "normalized_text": "stale",
                    "language": "english",
                    "intent": "ask_salary",
                    "slots": [],
                    "split": "test",
                }
            ],
        )

        self.assertEqual(manifest["status"], "INCOMPLETE")
        self.assertEqual(manifest["validated_candidate_count"], 1)
        self.assertEqual(protected[0]["id"], "stale")

    def test_review_hash_mismatch_fails(self):
        candidate = build_candidate("candidate")
        review = build_review(candidate)
        review = review.model_copy(
            update={"candidate_sha256": "f" * 64}
        )

        manifest, protected = self.run_workflow(
            [candidate],
            [review],
        )

        self.assertEqual(manifest["status"], "FAILED")
        self.assertTrue(
            any("SHA-256 mismatch" in error for error in manifest["errors"])
        )
        self.assertEqual(protected, [])

    def test_candidate_hash_mismatch_fails(self):
        candidate = build_candidate("candidate")
        candidate = candidate.model_copy(
            update={"candidate_sha256": "f" * 64}
        )

        manifest, protected = self.run_workflow(
            [candidate],
            [build_review(candidate)],
            preexisting_protected=[
                {
                    "id": "stale",
                    "text": "stale",
                    "normalized_text": "stale",
                    "language": "english",
                    "intent": "ask_salary",
                    "slots": [],
                    "split": "test",
                }
            ],
        )

        self.assertEqual(manifest["status"], "FAILED")
        self.assertTrue(
            any("SHA-256 mismatch" in error for error in manifest["errors"])
        )
        self.assertEqual(protected[0]["id"], "stale")

    def test_duplicate_id_and_leakage_fail(self):
        candidate = build_candidate(
            "approved",
            text="A",
            slots=[],
        )
        approved_record = {
            "id": "approved",
            "text": "A",
            "normalized_text": "A",
            "language": "english",
            "intent": "ask_salary",
            "slots": [],
            "split": "train",
        }

        manifest, protected = self.run_workflow(
            [candidate],
            [build_review(candidate)],
            approved_records=[approved_record],
        )

        self.assertEqual(manifest["status"], "FAILED")
        self.assertTrue(
            any("Duplicate record ID" in error for error in manifest["errors"])
        )
        self.assertTrue(
            any("Split leakage" in error for error in manifest["errors"])
        )
        self.assertEqual(protected, [])

    def test_self_review_fails(self):
        candidate = build_candidate("candidate")
        review = build_review(candidate).model_copy(update={"reviewer": " AUTHOR "})
        manifest, protected = self.run_workflow([candidate], [review])
        self.assertEqual(manifest["status"], "FAILED")
        self.assertTrue(any("different reviewer" in error for error in manifest["errors"]))
        self.assertEqual(protected, [])

    def test_exact_312_distribution_passes(self):
        candidates = []
        reviews = []
        index = 0

        for intent in INTENTS:
            if intent == "compare_paths":
                continue
            for language, split_targets in SPLIT_COUNTS.items():
                for _ in range(split_targets["test"]):
                    candidate = build_candidate(
                        f"candidate-{index}",
                        intent=intent,
                        language=language,
                        text=f"unique-{index}",
                        slots=[],
                    )
                    candidates.append(candidate)
                    reviews.append(build_review(candidate))
                    index += 1

        for comparison_type, language_counts in (
            COMPARISON_LANGUAGE_COUNTS.items()
        ):
            for language, count in language_counts["test"].items():
                for _ in range(count):
                    slots, first, second = comparison_slots(
                        comparison_type,
                        index,
                    )
                    candidate = build_candidate(
                        f"candidate-{index}",
                        intent="compare_paths",
                        language=language,
                        comparison_type=comparison_type,
                        text=f"{first} {second}",
                        slots=slots,
                    )
                    candidates.append(candidate)
                    reviews.append(build_review(candidate))
                    index += 1

        manifest, protected = self.run_workflow(
            candidates,
            reviews,
        )

        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["validated_candidate_count"], 312)
        self.assertEqual(manifest["actual"], manifest["target"])
        self.assertEqual(len(protected), 312)
        expected = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in protected
        ).encode("utf-8")
        self.assertEqual(manifest["protected_test_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(manifest["leakage_check"]["not_checked"], ["train_validation_drafts"])

        changed = candidates[0].model_copy(update={"target_language": LanguageType.FORMAL_ARABIC})
        changed = changed.model_copy(update={"candidate_sha256": compute_candidate_sha256(changed)})
        candidates[0] = changed
        reviews[0] = build_review(changed)
        invalid_manifest, invalid_output = self.run_workflow(candidates, reviews)
        self.assertEqual(invalid_manifest["status"], "FAILED")
        self.assertEqual(invalid_output, [])

    def test_duplicate_candidate_messages_are_rejected(self):
        first = build_candidate("first", text="same")
        second = build_candidate("second", text="SAME")
        manifest, protected = self.run_workflow(
            [first, second], [build_review(first), build_review(second)]
        )
        self.assertEqual(manifest["status"], "FAILED")
        self.assertTrue(any("Duplicate normalized message" in error for error in manifest["errors"]))
        self.assertEqual(protected, [])

    def test_missing_provenance_attestation_is_rejected(self):
        from pydantic import ValidationError

        candidate = build_candidate("candidate")
        data = candidate.model_dump()
        del data["human_authored"]
        with self.assertRaises(ValidationError):
            TestCandidate.model_validate(data)
        data = build_review(candidate).model_dump()
        del data["independent_review"]
        with self.assertRaises(ValidationError):
            TestReview.model_validate(data)

    def test_normalized_slot_offsets_are_validated(self):
        from src.data.test_curation.workflow import _candidate_to_dataset_record

        candidate = build_candidate(
            "candidate", text="Salary for nurse?", slots=[("job_title", "nurse")]
        )
        record = _candidate_to_dataset_record(candidate)
        slot = record.slots[0]
        self.assertEqual(record.normalized_text[slot.start:slot.end], slot.value)
        self.assertEqual((slot.start, slot.end), (11, 16))

    def test_publish_never_overwrites_or_deletes_existing_files(self):
        from src.data.test_curation.workflow import _publish

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, manifest = root / "output.jsonl", root / "manifest.json"
            output.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                _publish(output, manifest, b"new", {"status": "PASS"})
            self.assertEqual(output.read_bytes(), b"existing")
            self.assertFalse(manifest.exists())
            output.unlink()
            manifest.write_bytes(b"existing manifest")
            with self.assertRaises(FileExistsError):
                _publish(output, manifest, b"new", {"status": "PASS"})
            self.assertEqual(manifest.read_bytes(), b"existing manifest")
            self.assertFalse(output.exists())

    def test_interrupted_publish_never_creates_pass_manifest(self):
        from src.data.test_curation.workflow import _publish

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, manifest = root / "output.jsonl", root / "manifest.json"
            real_link = __import__("os").link

            def interrupted(source, target):
                if target == manifest:
                    raise OSError("interrupted")
                real_link(source, target)

            with patch("src.data.test_curation.workflow.os.link", side_effect=interrupted):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    _publish(output, manifest, b"content", {"status": "PASS"})
            self.assertEqual(output.read_bytes(), b"content")
            self.assertFalse(manifest.exists())
            with self.assertRaises(FileExistsError):
                _publish(output, manifest, b"replacement", {"status": "PASS"})

    def test_verify_detects_tampering(self):
        from src.data.test_curation.workflow import _publish

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, manifest = root / "output.jsonl", root / "manifest.json"
            content = b"content"
            _publish(output, manifest, content, {
                "status": "PASS",
                "protected_test_sha256": hashlib.sha256(content).hexdigest(),
            })
            self.assertTrue(verify_published_test(output, manifest))
            output.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_published_test(output, manifest)

    def test_manual_entry_and_independent_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates, reviews = root / "candidates.jsonl", root / "reviews.jsonl"
            candidate = add_candidate(
                "candidate-1", "ask_salary", "english", None,
                "Salary for nurse?", [{"name": "job_title", "value": "nurse"}],
                "Author", "human-authored", candidates,
            )
            self.assertEqual(candidate.candidate_sha256, compute_candidate_sha256(candidate))
            with self.assertRaisesRegex(ValueError, "different from the author"):
                review_candidate("candidate-1", " author ", ReviewStatus.APPROVED, "", candidates, reviews)
            self.assertFalse(reviews.exists())
            review = review_candidate("candidate-1", "Reviewer", ReviewStatus.APPROVED, "", candidates, reviews)
            self.assertEqual(review.candidate_sha256, candidate.candidate_sha256)
            with self.assertRaisesRegex(ValueError, "already has a review"):
                review_candidate("candidate-1", "Other", ReviewStatus.APPROVED, "", candidates, reviews)
            self.assertEqual(len(reviews.read_text(encoding="utf-8").splitlines()), 1)

    def test_author_batch_saves_and_resumes_without_modifying_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, progress = root / "batch.jsonl", root / "authored.jsonl"
            write_authoring_template(template)
            original = template.read_bytes()
            first = iter([
                "  A nurse?  ", "Author One", "2026-12-19T13:00:00+03:00",
                "self-authored", "job_title", "nurse", "", "yes", ":quit",
            ])
            with patch("builtins.input", side_effect=first), patch("builtins.print"):
                self.assertEqual(author_batch(template, progress), (1, 2))
            stored = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(stored[0]["candidate"]["text"], "  A nurse?  ")
            self.assertEqual(stored[0]["candidate"]["candidate_id"], "test-001")
            self.assertEqual(stored[0]["candidate"]["target_intent"], "ask_salary")
            self.assertEqual(stored[0]["candidate"]["target_language"], "english")
            self.assertTrue(stored[0]["candidate"]["human_authored"])
            self.assertIsNone(stored[0]["review"])
            saved_candidate = TestCandidate.model_validate(stored[0]["candidate"])
            self.assertEqual(saved_candidate.candidate_sha256, compute_candidate_sha256(saved_candidate))
            self.assertEqual(template.read_bytes(), original)
            second = iter([
                "Text B", "Author Two", "2026-12-19T13:02:00+03:00",
                "self-authored", "", "yes",
            ])
            with patch("builtins.input", side_effect=second), patch("builtins.print"):
                self.assertEqual(author_batch(template, progress), (2, 2))
            stored = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([entry["candidate"]["candidate_id"] for entry in stored], ["test-001", "test-002"])
            self.assertEqual(stored[1]["candidate"]["target_intent"], "ask_scholarship")
            self.assertEqual(stored[1]["candidate"]["target_language"], "formal_arabic")
            self.assertEqual(template.read_bytes(), original)
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                ["authored.jsonl", "batch.jsonl"],
            )

    def test_author_batch_rejects_invalid_entries_and_requires_attestation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, progress = root / "batch.jsonl", root / "authored.jsonl"
            write_authoring_template(template)
            values = iter([
                "Text", "Author", "invalid-time", "source", "",
                "Text", "Author", "2026-12-19T13:00:00+03:00", "source", "major", "missing", "",
                "Text", "Author", "2026-12-19T13:00:00+03:00", "source", "", "no",
            ])
            with patch("builtins.input", side_effect=values), patch("builtins.print"):
                self.assertEqual(author_batch(template, progress), (0, 2))
            self.assertFalse(progress.exists())

    def test_author_batch_interruption_preserves_previous_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, progress = root / "batch.jsonl", root / "authored.jsonl"
            write_authoring_template(template)
            first = iter(["Text A", "Author", "2026-12-19T13:00:00+03:00", "source", "", "yes", ":quit"])
            with patch("builtins.input", side_effect=first), patch("builtins.print"):
                author_batch(template, progress)
            previous = progress.read_bytes()
            second = iter(["Text B", "Author", "2026-12-19T13:01:00+03:00", "source", "", "yes"])
            with patch("builtins.input", side_effect=second), patch("builtins.print"):
                with patch("src.data.test_curation.manual.os.replace", side_effect=OSError("interrupted")):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        author_batch(template, progress)
            self.assertEqual(progress.read_bytes(), previous)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["authored.jsonl", "batch.jsonl"])

    def test_author_batch_detects_changed_template_before_resuming(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, progress = root / "batch.jsonl", root / "authored.jsonl"
            write_authoring_template(template)
            values = iter(["Text A", "Author", "2026-12-19T13:00:00+03:00", "source", "", "yes", ":quit"])
            with patch("builtins.input", side_effect=values), patch("builtins.print"):
                author_batch(template, progress)
            previous = progress.read_bytes()
            template.write_text(
                template.read_text(encoding="utf-8").replace('"ask_salary"', '"ask_career_path"'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match template"):
                author_batch(template, progress)
            self.assertEqual(progress.read_bytes(), previous)

    def test_author_batch_cli_dispatches_without_importing(self):
        from src.data.test_curation import manual

        with patch.object(sys, "argv", ["manual", "author-batch"]):
            with patch.object(manual, "author_batch", return_value=(0, 20)) as author:
                with patch.object(manual, "import_batch") as importer:
                    with patch("builtins.print"):
                        self.assertEqual(manual.main(), 0)
        author.assert_called_once_with()
        importer.assert_not_called()

    def test_manual_entry_rejects_ambiguous_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            candidates = Path(directory) / "candidates.jsonl"
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                add_candidate(
                    "candidate-1", "ask_salary", "english", None,
                    "nurse or nurse?", [{"name": "job_title", "value": "nurse"}],
                    "Author", "human-authored", candidates,
                )
            self.assertFalse(candidates.exists())

    def test_revision_requires_notes_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates, reviews = root / "candidates.jsonl", root / "reviews.jsonl"
            original = add_candidate(
                "original", "ask_salary", "english", None,
                "Salary?", [], "Author", "human-authored", candidates,
            )
            with self.assertRaisesRegex(ValueError, "require notes"):
                review_candidate("original", "Reviewer", ReviewStatus.NEEDS_REVISION, "", candidates, reviews)
            review_candidate("original", "Reviewer", ReviewStatus.NEEDS_REVISION, "Clarify intent", candidates, reviews)
            updated = add_candidate(
                "corrected", "ask_salary", "english", None,
                "Nurse salary?", [{"name": "job_title", "value": "Nurse"}],
                "Author", "human-authored", candidates,
            )
            review_candidate("corrected", "Reviewer", ReviewStatus.APPROVED, "", candidates, reviews)
            stored = [json.loads(line) for line in candidates.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["candidate_id"] for record in stored], ["original", "corrected"])
            self.assertEqual(stored[0]["candidate_sha256"], original.candidate_sha256)
            self.assertNotEqual(updated.candidate_sha256, original.candidate_sha256)

    def test_curation_never_reads_training_drafts(self):
        real_open, real_io_open = builtins.open, io.open

        def guarded_opener(opener):
            def open_file(file, *args, **kwargs):
                if isinstance(file, (str, Path)) and Path(file).resolve() == DRAFTS_PATH.resolve():
                    raise AssertionError("Training drafts must not be accessed.")
                return opener(file, *args, **kwargs)
            return open_file

        with patch("builtins.open", side_effect=guarded_opener(real_open)):
            with patch("io.open", side_effect=guarded_opener(real_io_open)):
                manifest, _ = self.run_workflow([], [])
        self.assertEqual(manifest["status"], "INCOMPLETE")
        self.assertIn("train_validation_drafts", manifest["leakage_check"]["not_checked"])

    def test_bulk_import_preserves_provenance_and_integrates_with_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            candidates.write_bytes(b"")
            reviews.write_bytes(b"")
            candidate = build_candidate("first", text="Salary for nurse?", slots=[("job_title", "nurse")])
            review = build_review(candidate)
            pending = build_candidate("second", text="How much?", slots=[])
            source.write_text(
                json.dumps({"candidate": candidate.model_dump(mode="json"), "review": review.model_dump(mode="json")}, ensure_ascii=False)
                + "\n"
                + json.dumps({"candidate": pending.model_dump(mode="json")}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(import_batch(source, candidates, reviews), (2, 1))
            self.assertEqual(candidates.read_bytes(), b"")
            self.assertEqual(reviews.read_bytes(), b"")
            imported = _load(candidates, TestCandidate)
            imported_reviews = _load(reviews, TestReview)
            self.assertEqual(imported[0], candidate)
            self.assertEqual(imported_reviews[0], review)
            self.assertEqual(imported[0].text, "Salary for nurse?")
            self.assertEqual(imported[0].candidate_sha256, imported_reviews[0].candidate_sha256)
            with self.assertRaisesRegex(ValueError, "already has a review"):
                review_candidate("first", "Other", ReviewStatus.APPROVED, "", candidates, reviews)
            review_candidate("second", "reviewer", ReviewStatus.APPROVED, "", candidates, reviews)
            approved = root / "approved.jsonl"
            approved.write_text("", encoding="utf-8")
            manifest = curate_protected_test(
                candidates_path=candidates,
                reviews_path=reviews,
                approved_path=approved,
                protected_test_path=root / "protected.jsonl",
                manifest_path=root / "manifest.json",
            )
            self.assertEqual(manifest["approved_candidate_count"], 2)
            self.assertEqual(manifest["errors"], [])
            self.assertFalse((root / "protected.jsonl").exists())

    def test_bulk_rejects_entire_batch_for_invalid_or_duplicate_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            original = build_candidate("existing")
            write_jsonl(candidates, [original])
            reviews.write_bytes(b"")
            before = candidates.read_bytes(), reviews.read_bytes()
            first = build_candidate("new")
            for second in (
                {"candidate": first.model_dump(mode="json")},
                {"candidate": original.model_dump(mode="json")},
                {"candidate": {**build_candidate("bad").model_dump(mode="json"), "target_intent": "invalid"}},
                {"candidate": build_candidate("bad-hash").model_dump(mode="json"), "review": {
                    **build_review(build_candidate("bad-hash")).model_dump(mode="json"),
                    "candidate_sha256": "f" * 64,
                }},
            ):
                with self.subTest(second=second):
                    source.write_text(
                        json.dumps({"candidate": first.model_dump(mode="json")}) + "\n"
                        + json.dumps(second) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        import_batch(source, candidates, reviews)
                    self.assertEqual((candidates.read_bytes(), reviews.read_bytes()), before)
                    self.assertEqual(list(root.glob(".test-bulk-*.json")), [])
                    self.assertEqual(_load(candidates, TestCandidate), [original])

    def test_bulk_review_requires_independence_and_matching_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            candidate = build_candidate("first")
            review = build_review(candidate).model_dump(mode="json")
            review["reviewer"] = "AUTHOR"
            source.write_text(
                json.dumps({"candidate": candidate.model_dump(mode="json"), "review": review}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "different from the author"):
                import_batch(source, candidates, reviews)
            self.assertEqual(list(root.glob(".test-bulk-*.json")), [])
            self.assertFalse(candidates.exists())
            self.assertFalse(reviews.exists())

    def test_bulk_import_interruption_does_not_expose_partial_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            candidate = build_candidate("first")
            source.write_text(
                json.dumps({"candidate": candidate.model_dump(mode="json"), "review": build_review(candidate).model_dump(mode="json")}) + "\n",
                encoding="utf-8",
            )
            with patch("src.data.test_curation.manual.os.link", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    import_batch(source, candidates, reviews)
            self.assertEqual(list(root.glob(".test-bulk-*.json")), [])
            self.assertEqual(_load(candidates, TestCandidate), [])
            self.assertEqual(_load(reviews, TestReview), [])

    def test_bulk_import_computes_missing_hashes_without_changing_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            candidate = build_candidate("first", text="  Human text?  ")
            candidate_data = candidate.model_dump(mode="json")
            del candidate_data["candidate_sha256"]
            review = build_review(candidate).model_dump(mode="json")
            del review["candidate_id"]
            del review["candidate_sha256"]
            source.write_text(json.dumps({"candidate": candidate_data, "review": review}) + "\n", encoding="utf-8")
            self.assertEqual(import_batch(source, candidates, reviews), (1, 1))
            imported = _load(candidates, TestCandidate)[0]
            self.assertEqual(imported.text, "  Human text?  ")
            self.assertEqual(imported.candidate_sha256, compute_candidate_sha256(imported))
            self.assertEqual(_load(reviews, TestReview)[0].candidate_sha256, imported.candidate_sha256)

    def test_bulk_rejects_duplicate_review_ids_before_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            first, second = build_candidate("first"), build_candidate("second")
            first_review, second_review = build_review(first), build_review(second)
            second_review = second_review.model_copy(update={"review_id": first_review.review_id})
            source.write_text(
                json.dumps({"candidate": first.model_dump(mode="json"), "review": first_review.model_dump(mode="json")}) + "\n"
                + json.dumps({"candidate": second.model_dump(mode="json"), "review": second_review.model_dump(mode="json")}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate review ID"):
                import_batch(source, candidates, reviews)
            self.assertEqual(list(root.glob(".test-bulk-*.json")), [])

    def test_bulk_import_cli_parses_file_option(self):
        from src.data.test_curation import manual

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidates, reviews = root / "batch.jsonl", root / "candidates.jsonl", root / "reviews.jsonl"
            candidate = build_candidate("first")
            source.write_text(
                json.dumps({"candidate": candidate.model_dump(mode="json")}) + "\n",
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["manual", "import", "--file", str(source)]):
                with patch.object(manual, "import_batch", side_effect=lambda path: import_batch(path, candidates, reviews)):
                    with patch("builtins.print"):
                        self.assertEqual(manual.main(), 0)
            self.assertEqual(_load(candidates, TestCandidate), [candidate])


if __name__ == "__main__":
    unittest.main()
