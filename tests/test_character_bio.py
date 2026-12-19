import unittest

from src.data.validate_dataset import Slot, SlotType
from src.models.character_bio import (
    build_character_bio,
    decode_character_bio,
    map_characters,
)


def slot(name, text, start, end):
    return {"name": name, "value": text[start:end], "start": start, "end": end}


class CharacterAlignmentTests(unittest.TestCase):
    def test_clitic_boundary_inside_single_token(self):
        text = "وقطاع"
        self.assertEqual(
            map_characters(text, [(0, 0), (0, 5), (0, 0)], [1, 0, 1], [1, 1, 1]),
            [1, 1, 1, 1, 1],
        )
        gold = [slot("industry", text, 1, 5)]
        labels = build_character_bio(text, gold)
        self.assertEqual(labels, ["O", "B-industry", "I-industry", "I-industry", "I-industry"])
        self.assertEqual(decode_character_bio(text, labels), gold)

    def test_english_multiword_entity_keeps_uncovered_space(self):
        text = "software engineer"
        mapping = map_characters(text, [(0, 8), (9, 17)], [0, 0], [1, 1])
        self.assertEqual(mapping, [0] * 8 + [None] + [1] * 8)
        gold = [slot("job_title", text, 0, 17)]
        labels = build_character_bio(text, gold)
        self.assertEqual(labels, ["B-job_title"] + ["I-job_title"] * 16)
        self.assertEqual(decode_character_bio(text, labels), gold)

    def test_arabizi_unknown_token_and_padding(self):
        text = "shu 3elm?"
        offsets = [(0, 0), (0, 3), (4, 8), (8, 9), (0, 0), (0, 0)]
        self.assertEqual(
            map_characters(text, offsets, [1, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 0]),
            [1, 1, 1, None, 2, 2, 2, 2, 3],
        )
        gold = [slot("major", text, 4, 8)]
        self.assertEqual(decode_character_bio(text, build_character_bio(text, gold)), gold)

    def test_supplementary_unicode_uses_python_code_points(self):
        text = "🎓 طب"
        gold = [slot("major", text, 2, 4)]
        self.assertEqual(
            map_characters(text, [(0, 1), (2, 4)], [0, 0], [1, 1]),
            [0, None, 1, 1],
        )
        self.assertEqual(decode_character_bio(text, build_character_bio(text, gold)), gold)

    def test_special_and_padding_tokens_are_not_mapped(self):
        self.assertEqual(
            map_characters("ab", [(0, 2), (0, 2), (0, 2)], [1, 0, 0], [1, 1, 0]),
            [1, 1],
        )

    def test_invalid_token_offsets_are_rejected(self):
        for offset in [(-1, 1), (0, 3), (2, 1), (0, 0), (0,), (0, 1, 2),
                       ("0", 1), (False, 1)]:
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    map_characters("ab", [offset], [0], [1])
        with self.assertRaisesRegex(ValueError, "overlap"):
            map_characters("abc", [(0, 2), (1, 3)], [0, 0], [1, 1])

    def test_unordered_offsets_are_rejected_without_reordering(self):
        with self.assertRaisesRegex(ValueError, "unordered"):
            map_characters("ab", [(1, 2), (0, 1)], [0, 0], [1, 1])
        with self.assertRaisesRegex(ValueError, "unordered"):
            map_characters("abc", [(1, 3), (0, 2)], [0, 0], [1, 1])
        self.assertEqual(
            map_characters("ab cd", [(0, 2), (4, 5), (3, 5), (0, 0)],
                           [0, 0, 0, 1], [1, 0, 1, 1]),
            [0, 0, None, 2, 2],
        )

    def test_special_and_padding_offsets_are_validated(self):
        for special, active in ((1, 1), (0, 0)):
            for offset in ((-1, 0), (0, 3), (2, 1), (0,), ("0", 1)):
                with self.subTest(special=special, active=active, offset=offset):
                    with self.assertRaises(ValueError):
                        map_characters("ab", [offset], [special], [active])
        self.assertEqual(
            map_characters("a", [(0, 0), (0, 1), (1, 1)], [1, 0, 0], [1, 1, 0]),
            [1],
        )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            map_characters("a", [(0, 0)], [0], [1])

    def test_mask_lengths_and_values_are_validated(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            map_characters("a", [(0, 1)], [], [1])
        for mask in ([2], ["1"], [None]):
            with self.subTest(mask=mask):
                with self.assertRaisesRegex(ValueError, "masks"):
                    map_characters("a", [(0, 1)], mask, [1])

    def test_token_limit_counts_physical_width_including_padding(self):
        offsets = [(0, 1)] + [(0, 0)] * 127
        special = [0] + [1] * 127
        active = [1] * 128
        self.assertEqual(map_characters("x", offsets, special, active), [0])
        with self.assertRaisesRegex(ValueError, "128-token"):
            map_characters("x", offsets + [(0, 0)], special + [1], active + [1])
        with self.assertRaisesRegex(ValueError, "128-token"):
            map_characters("x", [(0, 0)] * 128 + [(0, 1)], [1] * 128 + [0], [0] * 128 + [1])
        self.assertEqual(
            map_characters("x", [(0, 0)] * 127 + [(0, 1)], [1] * 127 + [0], [0] * 127 + [1]),
            [127],
        )


class CharacterBioTests(unittest.TestCase):
    def test_all_existing_slot_types_round_trip(self):
        for name in SlotType:
            with self.subTest(name=name):
                gold = [slot(name.value, "x", 0, 1)]
                labels = build_character_bio("x", gold)
                self.assertEqual(labels, [f"B-{name.value}"])
                self.assertEqual(decode_character_bio("x", labels), gold)

    def test_adjacent_same_type_entities_remain_distinct(self):
        text = "abCD"
        gold = [slot("major", text, 0, 2), slot("major", text, 2, 4)]
        labels = build_character_bio(text, list(reversed(gold)))
        self.assertEqual(labels, ["B-major", "I-major", "B-major", "I-major"])
        self.assertEqual(decode_character_bio(text, labels), gold)

    def test_repeated_values_keep_distinct_offsets(self):
        text = "abc abc"
        gold = [slot("major", text, 0, 3), slot("major", text, 4, 7)]
        self.assertEqual(decode_character_bio(text, build_character_bio(text, gold)), gold)

    def test_slot_objects_and_empty_slots(self):
        text = "a b"
        gold = Slot.model_validate(slot("city", text, 2, 3))
        self.assertEqual(build_character_bio(text, [gold]), ["O", "O", "B-city"])
        self.assertEqual(build_character_bio(text, []), ["O", "O", "O"])
        self.assertEqual(decode_character_bio(text, ["O"] * 3), [])
        self.assertEqual(build_character_bio("", []), [])
        self.assertEqual(decode_character_bio("", []), [])

    def test_raw_offsets_are_strict_before_schema_coercion(self):
        for start, end in ((False, 1), (0, "1")):
            raw = {"name": "major", "value": "a", "start": start, "end": end}
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "offsets must be integers"):
                    build_character_bio("a", [raw])
                parsed = Slot.model_validate(raw)
                self.assertEqual(build_character_bio("a", [parsed]), ["B-major"])
        valid = Slot.model_validate({"name": "major", "value": "a", "start": 0, "end": 1})
        self.assertEqual(build_character_bio("a", [valid]), ["B-major"])

    def test_raw_string_fields_are_strict_before_schema_coercion(self):
        class StringSubclass(str):
            pass

        valid = {"name": "major", "value": "major", "start": 0, "end": 5}
        self.assertEqual(build_character_bio("major", [valid]), ["B-major"] + ["I-major"] * 4)
        for field, value in (
            ("name", 1),
            ("name", SlotType.MAJOR),
            ("value", b"major"),
            ("value", StringSubclass("major")),
        ):
            with self.subTest(field=field, value=value):
                raw = {**valid, field: value}
                with self.assertRaisesRegex(ValueError, "name and value must be strings"):
                    build_character_bio("major", [raw])

    def test_slot_validation_and_overlap_rejection(self):
        text = "abcd"
        invalid = [
            {"name": "major", "value": "", "start": 0, "end": 0},
            {"name": "major", "value": "a", "start": -1, "end": 1},
            {"name": "major", "value": "a", "start": 0, "end": 5},
            {"name": "major", "value": "a", "start": 2, "end": 1},
            {"name": "major", "value": "b", "start": 0, "end": 1},
            {"name": "invalid", "value": "a", "start": 0, "end": 1},
            {"name": "major", "value": "a", "start": False, "end": 1},
            {"name": "major", "value": "a", "start": "0", "end": 1},
        ]
        for item in invalid:
            with self.subTest(slot=item):
                with self.assertRaises(ValueError):
                    build_character_bio(text, [item])
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_character_bio(text, [slot("major", text, 0, 3), slot("city", text, 2, 4)])

    def test_invalid_transitions_and_labels_are_rejected(self):
        invalid = [
            ["I-major", "O"],
            ["B-major", "I-city"],
            ["O", "I-major"],
            ["B-invalid", "O"],
            ["B-major"],
            ["B-major", 0],
        ]
        for labels in invalid:
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    decode_character_bio("ab", labels)
        with self.assertRaises(ValueError):
            decode_character_bio("ab", "OO")

    def test_whitespace_only_decoded_slot_is_rejected_without_trimming(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            decode_character_bio(" a", ["B-major", "O"])
        text = " a"
        self.assertEqual(
            decode_character_bio(text, ["B-major", "I-major"]),
            [slot("major", text, 0, 2)],
        )

    def test_character_limit_is_enforced_by_all_helpers(self):
        text = "x" * 512
        self.assertEqual(len(map_characters(text, [(0, len(text))], [0], [1])), 512)
        self.assertEqual(len(build_character_bio(text, [])), 512)
        self.assertEqual(decode_character_bio(text, ["O"] * 512), [])
        too_long = text + "x"
        for operation in (
            lambda: map_characters(too_long, [(0, len(too_long))], [0], [1]),
            lambda: build_character_bio(too_long, []),
            lambda: decode_character_bio(too_long, ["O"] * len(too_long)),
        ):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(ValueError, "512-character"):
                    operation()


if __name__ == "__main__":
    unittest.main()
