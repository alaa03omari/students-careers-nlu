import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.data.test_curation.constrained_probe import BANKS, Selection, render_variant, select_variant
from src.data.test_curation.synthetic import _repetition_error


class ConstrainedProbeTests(unittest.TestCase):
    def test_allowed_combinations_preserve_source_slots_and_offsets(self):
        for intent, bank in BANKS.items():
            for frame in range(3):
                for phrase in range(3):
                    for entities in range(3):
                        with self.subTest(intent=intent, frame=frame, phrase=phrase, entities=entities):
                            selection = Selection(frame=frame, phrase=phrase, entities=entities)
                            record = render_variant(intent, selection, 1)
                            self.assertIn(bank.phrases[phrase], record.text)
                            self.assertEqual(len(record.slots), len(bank.entities[entities]))
                            for source, slot in zip(bank.entities[entities], record.slots):
                                self.assertIn(source, record.text)
                                self.assertEqual(record.normalized_text[slot.start:slot.end], slot.value)
                            self.assertEqual(record.intent.value, intent)
                            self.assertEqual(record.language.value, "code_switching")

    def test_model_cannot_insert_text_or_select_outside_banks(self):
        for response in (
            {"frame": 3, "phrase": 0, "entities": 0},
            {"frame": 0, "phrase": 0, "entities": 0, "text": "invented"},
        ):
            with self.subTest(response=response), \
                 patch("src.data.test_curation.constrained_probe._ollama_json", return_value=response):
                with self.assertRaises(ValidationError):
                    select_variant("ask_salary", "local-model", 42, [])

    def test_repeated_template_remains_flagged(self):
        first = render_variant("ask_salary", Selection(frame=0, phrase=0, entities=0), 1)
        second = render_variant("ask_salary", Selection(frame=0, phrase=0, entities=1), 2)
        self.assertEqual(_repetition_error(second, [first]), "Repeated template with substituted entities.")


if __name__ == "__main__":
    unittest.main()
