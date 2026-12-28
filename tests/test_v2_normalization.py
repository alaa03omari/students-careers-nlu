import dataclasses
import unicodedata
import unittest

from src.data import v2_normalization as normalization
from src.data.normalization import normalize_text as normalize_text_v1


class V2NormalizationTests(unittest.TestCase):
    def assertMapped(self, result, mapped, original_span, normalized_span):
        self.assertEqual(mapped.status, normalization.MappingStatus.MAPPED)
        self.assertEqual(mapped.original_span, original_span)
        self.assertEqual(mapped.normalized_span, normalized_span)
        self.assertEqual(mapped.normalization_version, normalization.NORMALIZATION_VERSION)
        self.assertLessEqual(0, original_span[0])
        self.assertLess(original_span[0], original_span[1])
        self.assertLessEqual(original_span[1], len(result.original_text))
        self.assertLessEqual(0, normalized_span[0])
        self.assertLess(normalized_span[0], normalized_span[1])
        self.assertLessEqual(normalized_span[1], len(result.normalized_text))
        self.assertEqual(
            normalization.original_span_to_normalized(
                result, original_span[0], original_span[1]
            ).normalized_span,
            normalized_span,
        )
        self.assertEqual(
            normalization.normalized_span_to_original(
                result, normalized_span[0], normalized_span[1]
            ).original_span,
            original_span,
        )

    def test_approved_runtime_and_version_are_independent(self):
        runtime = normalization.verify_runtime()
        self.assertEqual(runtime.python_version, "3.14.5")
        self.assertEqual(runtime.unicode_database_version, "16.0.0")
        self.assertEqual(
            normalization.NORMALIZATION_VERSION,
            "scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1",
        )
        self.assertEqual(runtime.normalization_version, normalization.NORMALIZATION_VERSION)

    def test_runtime_python_mismatch_fails_independently(self):
        with self.assertRaises(normalization.UnsupportedNormalizationRuntime):
            normalization._check_runtime_values((3, 14, 4), "16.0.0")

    def test_runtime_unicode_mismatch_fails_independently(self):
        with self.assertRaises(normalization.UnsupportedNormalizationRuntime):
            normalization._check_runtime_values((3, 14, 5), "15.0.0")

    def test_normalization_is_deterministic_for_same_text_and_runtime(self):
        text = "\u0623\u064e\u0631\u064a\u062f  Software\tEngineering \U0001f600"
        first = normalization.normalize_with_offsets(text)
        second = normalization.normalize_with_offsets(text)
        self.assertEqual(first, second)

    def test_exact_unicode_white_space_set(self):
        expected = frozenset(
            (*range(0x0009, 0x000E), 0x0020, 0x0085, 0x00A0, 0x1680,
             *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)
        )
        self.assertEqual(normalization.WHITE_SPACE_CODEPOINTS, expected)

    def test_zero_width_joiners_and_variation_selectors_are_not_whitespace(self):
        for codepoint in (0x200B, 0x200C, 0x200D, 0xFE0F, 0xFE0E):
            self.assertNotIn(codepoint, normalization.WHITE_SPACE_CODEPOINTS)
        text = "\u200b\u200c\u200d\ufe0f"
        result = normalization.normalize_with_offsets(text)
        # The first three characters are not whitespace and survive. VS16 is
        # removed by the earlier general Mn rule, not by whitespace handling.
        self.assertEqual(result.normalized_text, "\u200b\u200c\u200d")

    def test_nfd_one_to_many_decomposition_is_atomic(self):
        result = normalization.normalize_with_offsets("\u1ea5")
        self.assertEqual(result.normalized_text, "a")
        self.assertEqual(len(result.groups), 1)
        group = result.groups[0]
        self.assertEqual((group.source_start, group.source_end), (0, 1))
        self.assertEqual((group.normalized_start, group.normalized_end), (0, 1))
        self.assertEqual(group.nfd_source_indices, (0, 0, 0))
        self.assertIn("nfd_decomposition", group.operations)

    def test_canonical_reordering_preserves_source_provenance(self):
        result = normalization.normalize_with_offsets("a\u0315\u0300")
        self.assertEqual(
            unicodedata.normalize("NFD", "a\u0315\u0300"), "a\u0300\u0315"
        )
        self.assertEqual(result.normalized_text, "a")
        group = result.groups[0]
        self.assertEqual((group.source_start, group.source_end), (0, 3))
        self.assertEqual(group.nfd_source_indices, (0, 2, 1))
        self.assertIn("canonical_reordering", group.operations)
        self.assertIn("mn_removal", group.operations)

    def test_equal_combining_class_order_is_stable(self):
        result = normalization.normalize_with_offsets("a\u0301\u0300")
        self.assertEqual(result.groups[0].nfd_source_indices, (0, 1, 2))
        self.assertNotIn("canonical_reordering", result.groups[0].operations)

    def test_orphan_leading_marks_remain_a_tombstone_group(self):
        result = normalization.normalize_with_offsets("\u0301\u0327a")
        self.assertEqual(result.normalized_text, "a")
        self.assertEqual(len(result.groups), 2)
        self.assertEqual(
            (result.groups[0].source_start, result.groups[0].source_end,
             result.groups[0].normalized_start, result.groups[0].normalized_end),
            (0, 2, 0, 0),
        )
        self.assertEqual(
            (result.groups[1].source_start, result.groups[1].source_end,
             result.groups[1].normalized_start, result.groups[1].normalized_end),
            (2, 3, 0, 1),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 2).status,
            normalization.MappingStatus.EMPTY,
        )
        self.assertEqual(
            normalization.normalized_span_to_original(result, 0, 1).original_span,
            (2, 3),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 3).status,
            normalization.MappingStatus.AMBIGUOUS,
        )

    def test_mn_is_removed_but_mc_and_me_are_retained(self):
        mc_text = "\u0915\u093e"
        me_text = "a\u20dd"
        self.assertEqual(unicodedata.category("\u093e"), "Mc")
        self.assertEqual(unicodedata.category("\u20dd"), "Me")
        self.assertEqual(normalization.normalize_with_offsets(mc_text).normalized_text, mc_text)
        self.assertEqual(normalization.normalize_with_offsets(me_text).normalized_text, me_text)
        self.assertEqual(
            normalization.normalize_with_offsets("a\u0301").normalized_text, "a"
        )

    def test_class_zero_mark_stays_atomic_with_preceding_starter(self):
        text = "A\u093eB"
        result = normalization.normalize_with_offsets(text)
        self.assertEqual(result.normalized_text, text)
        self.assertEqual(len(result.groups), 2)
        self.assertEqual(
            (result.groups[0].source_start, result.groups[0].source_end,
             result.groups[0].normalized_start, result.groups[0].normalized_end),
            (0, 2, 0, 2),
        )
        self.assertEqual(
            (result.groups[1].source_start, result.groups[1].source_end), (2, 3)
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 1).status,
            normalization.MappingStatus.AMBIGUOUS,
        )

    def test_decomposition_with_multiple_starters_is_one_atomic_group(self):
        result = normalization.normalize_with_offsets("\uac01")
        self.assertEqual(result.normalized_text, "\u1100\u1161\u11a8")
        self.assertEqual(len(result.groups), 1)
        self.assertEqual(result.groups[0].nfd_source_indices, (0, 0, 0))
        self.assertEqual(
            normalization.normalized_span_to_original(result, 0, 1).status,
            normalization.MappingStatus.AMBIGUOUS,
        )
        self.assertMapped(
            result,
            normalization.original_span_to_normalized(result, 0, 1),
            (0, 1),
            (0, 3),
        )

    def test_arabic_precomposed_and_decomposed_marks_map_as_whole_group(self):
        result = normalization.normalize_with_offsets("\u0623\u064e")
        self.assertEqual(result.normalized_text, "\u0627")
        self.assertEqual(len(result.groups), 1)
        self.assertEqual((result.groups[0].source_start, result.groups[0].source_end), (0, 2))
        self.assertMapped(
            result,
            normalization.original_span_to_normalized(result, 0, 2),
            (0, 2),
            (0, 1),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 1).status,
            normalization.MappingStatus.AMBIGUOUS,
        )

    def test_only_three_approved_alef_forms_are_folded(self):
        result = normalization.normalize_with_offsets("\u0623\u0625\u0622\u0671")
        self.assertEqual(result.normalized_text, "\u0627\u0627\u0627\u0671")

    def test_arabic_hamza_words_preserve_yeh_waw_hamza_and_remove_harakat(self):
        examples = {
            "\u0627\u0644\u0623\u0633\u0626\u0644\u0629": "\u0627\u0644\u0627\u0633\u064a\u0654\u0644\u0629",
            "\u0645\u0633\u0624\u0648\u0644": "\u0645\u0633\u0648\u0654\u0648\u0644",
            "\u0627\u0644\u0628\u064a\u0626\u0629": "\u0627\u0644\u0628\u064a\u064a\u0654\u0629",
            "\u0628\u0626\u0631": "\u0628\u064a\u0654\u0631",
            "\u0633\u064f\u0626\u0644": "\u0633\u064a\u0654\u0644",
        }
        for original, expected in examples.items():
            with self.subTest(original=original):
                self.assertEqual(
                    normalization.normalize_with_offsets(original).normalized_text,
                    expected,
                )
        # Ordinary vowel marks remain deleted, including when adjacent to a
        # retained hamza above.
        self.assertEqual(
            normalization.normalize_with_offsets("\u0633\u064f\u0626\u064e\u0644").normalized_text,
            "\u0633\u064a\u0654\u0644",
        )

    def test_hamza_above_preservation_is_contextual_and_canonical_form_independent(self):
        equivalent_pairs = (
            ("\u0626", "\u064a\u0654", "\u064a\u0654"),
            ("\u0624", "\u0648\u0654", "\u0648\u0654"),
        )
        for precomposed, decomposed, expected in equivalent_pairs:
            with self.subTest(precomposed=precomposed):
                self.assertEqual(
                    normalization.normalize_with_offsets(precomposed).normalized_text,
                    expected,
                )
                self.assertEqual(
                    normalization.normalize_with_offsets(decomposed).normalized_text,
                    expected,
                )

        for text in ("\u0654", "\u0627\u0654", "\u0628\u0654", "\u064a \u0654"):
            with self.subTest(text=text):
                result = normalization.normalize_with_offsets(text)
                self.assertNotIn("\u0654", result.normalized_text)

    def test_hamza_retention_preserves_atomic_provenance_and_round_trips(self):
        # A precomposed yeh-with-hamza expands to two normalized code points
        # while remaining one atomic source group.
        result = normalization.normalize_with_offsets("\u0626")
        self.assertEqual(result.normalized_text, "\u064a\u0654")
        self.assertEqual(len(result.groups), 1)
        self.assertEqual(
            (result.groups[0].source_start, result.groups[0].source_end,
             result.groups[0].normalized_start, result.groups[0].normalized_end),
            (0, 1, 0, 2),
        )
        self.assertIn("hamza_above_preservation", result.groups[0].operations)
        self.assertMapped(
            result,
            normalization.original_span_to_normalized(result, 0, 1),
            (0, 1),
            (0, 2),
        )
        self.assertEqual(
            normalization.normalized_span_to_original(result, 0, 1).status,
            normalization.MappingStatus.AMBIGUOUS,
        )

        decomposed = normalization.normalize_with_offsets("\u064a\u0654")
        self.assertEqual(len(decomposed.groups), 1)
        self.assertMapped(
            decomposed,
            normalization.normalized_span_to_original(decomposed, 0, 2),
            (0, 2),
            (0, 2),
        )

    def test_retained_hamza_survives_canonical_mark_reordering(self):
        text = "\u064a\u0315\u0654\u0300"
        result = normalization.normalize_with_offsets(text)
        self.assertEqual(result.normalized_text, "\u064a\u0654")
        self.assertIn("canonical_reordering", result.groups[0].operations)
        self.assertEqual(result.groups[0].nfd_source_indices, (0, 2, 3, 1))
        self.assertMapped(
            result,
            normalization.original_span_to_normalized(result, 0, len(text)),
            (0, 4),
            (0, 2),
        )

    def test_tatweel_internal_deletion_maps_contiguously(self):
        result = normalization.normalize_with_offsets("\u0637\u0640\u0628")
        self.assertEqual(result.normalized_text, "\u0637\u0628")
        self.assertMapped(
            result,
            normalization.normalized_span_to_original(result, 0, 2),
            (0, 3),
            (0, 2),
        )
        self.assertIn("tatweel_removal", result.groups[1].operations)

    def test_adjacent_tatweel_tombstones_are_inspected_and_excluded(self):
        result = normalization.normalize_with_offsets("\u0640\u0637\u0628\u0640")
        self.assertEqual(result.normalized_text, "\u0637\u0628")
        self.assertMapped(
            result,
            normalization.normalized_span_to_original(result, 0, 2),
            (1, 3),
            (0, 2),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 4).status,
            normalization.MappingStatus.AMBIGUOUS,
        )

    def test_deleted_character_between_whitespace_chars_is_in_collapsed_group(self):
        result = normalization.normalize_with_offsets("A \u0640\tB")
        self.assertEqual(result.normalized_text, "A B")
        whitespace_group = result.groups[1]
        self.assertEqual(
            (whitespace_group.source_start, whitespace_group.source_end,
             whitespace_group.normalized_start, whitespace_group.normalized_end),
            (1, 4, 1, 2),
        )
        self.assertIn("tatweel_removal", whitespace_group.operations)
        self.assertIn("whitespace_collapse", whitespace_group.operations)
        self.assertMapped(
            result,
            normalization.normalized_span_to_original(result, 1, 2),
            (1, 4),
            (1, 2),
        )

    def test_whitespace_runs_collapse_and_edge_runs_trim(self):
        result = normalization.normalize_with_offsets("\tA\u00a0")
        self.assertEqual(result.normalized_text, "A")
        self.assertEqual(
            normalization.normalized_span_to_original(result, 0, 1).original_span,
            (1, 2),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 3).status,
            normalization.MappingStatus.AMBIGUOUS,
        )
        self.assertTrue(any(
            "whitespace_trim" in group.operations
            for group in result.groups
            if group.normalized_start == group.normalized_end
        ))

    def test_whitespace_only_input_becomes_tombstone_and_empty_output(self):
        result = normalization.normalize_with_offsets(" \t\u00a0")
        self.assertEqual(result.normalized_text, "")
        self.assertEqual(len(result.groups), 1)
        self.assertEqual(
            (result.groups[0].source_start, result.groups[0].source_end,
             result.groups[0].normalized_start, result.groups[0].normalized_end),
            (0, 3, 0, 0),
        )
        self.assertEqual(
            normalization.original_span_to_normalized(result, 0, 3).status,
            normalization.MappingStatus.EMPTY,
        )

    def test_arabic_english_arabizi_and_mixed_text(self):
        examples = {
            "\u0628\u062f\u064a \u0623\u062f\u0631\u0633 Software Engineering":
                "\u0628\u062f\u064a \u0627\u062f\u0631\u0633 Software Engineering",
            "b\u062f\u064a adros software engineering":
                "b\u062f\u064a adros software engineering",
            "\u0623\u0631\u064a\u062f Computer Science":
                "\u0627\u0631\u064a\u062f Computer Science",
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(normalization.normalize_with_offsets(text).normalized_text,
                                 expected)

    def test_emoji_zwj_variation_and_supplementary_codepoints(self):
        text = "\U0001f600. \U0001f469\u200d\U0001f4bb\ufe0f."
        result = normalization.normalize_with_offsets(text)
        self.assertEqual(result.normalized_text, "\U0001f600. \U0001f469\u200d\U0001f4bb.")
        start = result.normalized_text.index("\U0001f469")
        end = start + len("\U0001f469\u200d\U0001f4bb")
        self.assertEqual(
            normalization.normalized_span_to_original(result, start, end).original_span,
            (start, start + len("\U0001f469\u200d\U0001f4bb\ufe0f")),
        )

    def test_python_codepoint_offsets_and_utf16_conversion_round_trip(self):
        text = "\U0001f600\U0001f600 \u0628\u062f\u064a \u0623\u062f\u0631\u0633 \u0627\u0644\u0637\u0651\u0628 \U0001f469\u200d\U0001f4bb"
        result = normalization.normalize_with_offsets(text)
        original_value = "\u0627\u0644\u0637\u0651\u0628"
        original_start = text.index(original_value)
        original_end = original_start + len(original_value)
        normalized_value = "\u0627\u0644\u0637\u0628"
        normalized_start = result.normalized_text.index(normalized_value)
        normalized_end = normalized_start + len(normalized_value)
        mapped = normalization.original_span_to_normalized(
            result, original_start, original_end
        )
        self.assertMapped(result, mapped, (original_start, original_end),
                          (normalized_start, normalized_end))
        self.assertEqual(text[original_start:original_end], original_value)

        def python_to_utf16_index(value, codepoint_index):
            return len(value[:codepoint_index].encode("utf-16-le")) // 2

        js_start = python_to_utf16_index(text, original_start)
        js_end = python_to_utf16_index(text, original_end)
        utf16_units = text.encode("utf-16-le")
        highlighted = utf16_units[js_start * 2:js_end * 2].decode("utf-16-le")
        self.assertEqual(highlighted, original_value)
        self.assertGreater(js_start, original_start)

    def test_emoji_inside_an_annotated_slot_is_preserved_exactly(self):
        value = "\U0001f600CS\U0001f600"
        text = "\u0627\u0628\u062f\u0623 " + value + " \u0627\u0644\u0622\u0646"
        result = normalization.normalize_with_offsets(text)
        original_start = text.index(value)
        normalized_start = result.normalized_text.index(value)
        mapped = normalization.original_span_to_normalized(
            result, original_start, original_start + len(value)
        )
        self.assertMapped(
            result, mapped, (original_start, original_start + len(value)),
            (normalized_start, normalized_start + len(value)),
        )
        self.assertEqual(text[mapped.original_span[0]:mapped.original_span[1]], value)

    def test_repeated_values_map_by_explicit_coordinates_not_order(self):
        text = "\u0637\u0628   \u0637\u0640\u0628"
        result = normalization.normalize_with_offsets(text)
        self.assertEqual(result.normalized_text, "\u0637\u0628 \u0637\u0628")
        second_start = result.normalized_text.rindex("\u0637\u0628")
        first = normalization.normalized_span_to_original(result, 0, 2)
        second = normalization.normalized_span_to_original(
            result, second_start, second_start + 2
        )
        self.assertMapped(result, first, (0, 2), (0, 2))
        self.assertMapped(result, second, (5, 8), (3, 5))
        reverse_call_order_second = normalization.normalized_span_to_original(
            result, second_start, second_start + 2
        )
        reverse_call_order_first = normalization.normalized_span_to_original(result, 0, 2)
        self.assertEqual(reverse_call_order_second, second)
        self.assertEqual(reverse_call_order_first, first)
        self.assertNotEqual(first.original_span, second.original_span)

    def test_value_only_repeated_lookup_without_coordinates_is_ambiguous(self):
        result = normalization.normalize_with_offsets("\u0637\u0628 \u0637\u0628")
        self.assertEqual(result.normalized_text.count("\u0637\u0628"), 2)
        missing_coordinates = normalization.normalized_span_to_original(
            result, None, None
        )
        self.assertEqual(missing_coordinates.status, normalization.MappingStatus.AMBIGUOUS)
        self.assertEqual(missing_coordinates.reason_code, "coordinates_required")

    def test_overlapping_candidate_spans_are_mapped_independently(self):
        result = normalization.normalize_with_offsets("abcd")
        first = normalization.original_span_to_normalized(result, 0, 2)
        second = normalization.original_span_to_normalized(result, 1, 3)
        self.assertMapped(result, first, (0, 2), (0, 2))
        self.assertMapped(result, second, (1, 3), (1, 3))

    def test_empty_spans_have_empty_status_in_both_coordinate_systems(self):
        result = normalization.normalize_with_offsets("abc")
        original_empty = normalization.original_span_to_normalized(result, 1, 1)
        normalized_empty = normalization.normalized_span_to_original(result, 2, 2)
        self.assertEqual(original_empty.status, normalization.MappingStatus.EMPTY)
        self.assertEqual(original_empty.original_span, (1, 1))
        self.assertEqual(normalized_empty.status, normalization.MappingStatus.EMPTY)
        self.assertEqual(normalized_empty.normalized_span, (2, 2))

    def test_invalid_offset_types_and_bounds_are_rejected(self):
        result = normalization.normalize_with_offsets("abc")
        invalid_calls = (
            (normalization.original_span_to_normalized, True, 2),
            (normalization.original_span_to_normalized, -1, 1),
            (normalization.original_span_to_normalized, 0, 4),
            (normalization.original_span_to_normalized, 2, 1),
            (normalization.normalized_span_to_original, 0, False),
            (normalization.normalized_span_to_original, -1, 1),
            (normalization.normalized_span_to_original, 0, 4),
            (normalization.normalized_span_to_original, 2, 1),
        )
        for function, start, end in invalid_calls:
            with self.subTest(function=function.__name__, start=start, end=end):
                self.assertEqual(
                    function(result, start, end).status,
                    normalization.MappingStatus.INVALID,
                )

    def test_corrupt_groups_and_boundary_index_are_invalid(self):
        result = normalization.normalize_with_offsets("abc")
        first = result.groups[0]
        broken_group = dataclasses.replace(first, source_start=1)
        broken_groups = (broken_group,) + result.groups[1:]
        bad_partition = dataclasses.replace(result, groups=broken_groups)
        self.assertEqual(
            normalization.original_span_to_normalized(bad_partition, 0, 1).status,
            normalization.MappingStatus.INVALID,
        )
        bad_index = dataclasses.replace(result, boundary_index=((0, (99,)),))
        self.assertEqual(
            normalization.normalized_span_to_original(bad_index, 0, 1).status,
            normalization.MappingStatus.INVALID,
        )

    def test_unsupported_result_version_is_invalid(self):
        result = normalization.normalize_with_offsets("abc")
        changed_version = dataclasses.replace(
            result,
            normalization_version="scnlu-norm-v1;ucd=16.0.0;whitespace=ws-set-v1",
        )
        mapped = normalization.original_span_to_normalized(changed_version, 0, 1)
        self.assertEqual(mapped.status, normalization.MappingStatus.INVALID)
        self.assertEqual(mapped.reason_code, "unsupported_normalization_version")

    def test_corrupt_nfd_provenance_is_invalid(self):
        result = normalization.normalize_with_offsets("a\u0301")
        bad_group = dataclasses.replace(result.groups[0], nfd_source_indices=(99,))
        bad_result = dataclasses.replace(result, groups=(bad_group,))
        mapped = normalization.original_span_to_normalized(bad_result, 0, 2)
        self.assertEqual(mapped.status, normalization.MappingStatus.INVALID)
        self.assertEqual(mapped.reason_code, "invalid_group_provenance")

    def test_normalized_span_mapping_is_separate_from_tokenizer_offsets(self):
        text = "\U0001f600 \u0623\u062f\u0631\u0633 Computer Science"
        result = normalization.normalize_with_offsets(text)
        # This pair represents offsets already returned by the unchanged
        # tokenizer against normalized_text; V2 mapping is the next step.
        token_start = result.normalized_text.index("Computer")
        token_end = token_start + len("Computer")
        mapped = normalization.normalized_span_to_original(
            result, token_start, token_end
        )
        self.assertEqual(mapped.status, normalization.MappingStatus.MAPPED)
        self.assertEqual(
            result.normalized_text[token_start:token_end], "Computer"
        )
        self.assertEqual(
            result.original_text[mapped.original_span[0]:mapped.original_span[1]],
            "Computer",
        )

    def test_v1_normalization_behavior_remains_unchanged(self):
        self.assertEqual(
            normalize_text_v1("\u0623\u064f\u0631\u064a\u062f \u062f\u0631\u0627\u0633\u0629 \u0627\u0644\u0637\u0651\u0628"),
            "\u0627\u0631\u064a\u062f \u062f\u0631\u0627\u0633\u0629 \u0627\u0644\u0637\u0628",
        )

    def test_source_partition_and_output_ranges_are_exact_for_varied_text(self):
        examples = (
            "",
            "\u0623\u064e\u0640  A",
            "a\u0315\u0300\u093e\u20dd",
            "\U0001f600\u200d\U0001f4bb \u0628\u062f\u064a",
            " \u0301\u0627\u0640\t\u0628 ",
            "\uac01\u0301X",
        )
        for text in examples:
            with self.subTest(text=text):
                result = normalization.normalize_with_offsets(text)
                source_cursor = 0
                normalized_cursor = 0
                for group in result.groups:
                    self.assertEqual(group.source_start, source_cursor)
                    self.assertEqual(group.normalized_start, normalized_cursor)
                    self.assertGreater(group.source_end, group.source_start)
                    self.assertGreaterEqual(group.normalized_end, group.normalized_start)
                    self.assertTrue(all(
                        group.source_start <= index < group.source_end
                        for index in group.nfd_source_indices
                    ))
                    source_cursor = group.source_end
                    normalized_cursor = group.normalized_end
                self.assertEqual(source_cursor, len(text))
                self.assertEqual(normalized_cursor, len(result.normalized_text))
                self.assertEqual(
                    result.boundary_index,
                    normalization._build_boundary_index(result.groups),
                )


if __name__ == "__main__":
    unittest.main()
