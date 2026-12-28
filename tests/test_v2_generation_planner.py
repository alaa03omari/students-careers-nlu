import hashlib
import json
import sys
import unittest
from dataclasses import replace

from src.data.generation.v2_planner import (
    GenerationPlannerConfig,
    MessageProfile,
    PlanCell,
    PlannerConfigurationError,
    allocate_intent_targets,
    build_generation_plan,
    validate_message_profile,
)
from src.data.taxonomy import IntentTypeV2


ARABIC_JORDANIAN = MessageProfile(
    language="arabic",
    dialect="jordanian",
    script_style="arabic_script",
    orthography="informal_arabic",
)
ARABIZI_UNKNOWN_DIALECT = MessageProfile(
    language="arabic",
    dialect="unknown",
    script_style="latin_script",
    orthography="arabizi",
)
MIXED = MessageProfile(
    language="mixed",
    dialect="unknown",
    script_style="mixed_arabic_latin",
    orthography="mixed",
)
ENGLISH = MessageProfile(
    language="english",
    dialect="not_applicable",
    script_style="latin_script",
    orthography="standard_english",
)


def sample_config(seed=41):
    cells = (
        PlanCell(
            count=2,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral",),
            segment_intents=("compare_paths",),
            dialogue_acts=("request",),
            length_class="short",
            slot_target_count=2,
            comparison_participant_count=2,
            social_mode="task_only",
        ),
        PlanCell(
            count=3,
            profile=MIXED,
            emotion_labels=("excitement", "anxiety"),
            segment_intents=("no_task", "ask_tuition_fees", "ask_major_courses"),
            dialogue_acts=("greeting", "question", "question"),
            segment_is_social=(True, False, False),
            length_class="long",
            slot_target_count=2,
            social_mode="mixed_social_task",
        ),
        PlanCell(
            count=5,
            profile=ENGLISH,
            emotion_labels=("neutral",),
            segment_intents=("out_of_scope",),
            dialogue_acts=("request",),
            length_class="short",
            slot_target_count=0,
            social_mode="task_only",
        ),
        PlanCell(
            count=1,
            profile=ARABIZI_UNKNOWN_DIALECT,
            emotion_labels=("gratitude",),
            segment_intents=("no_task",),
            dialogue_acts=("thanks",),
            segment_is_social=(True,),
            length_class="short",
            slot_target_count=0,
            social_mode="social_only",
        ),
    )
    return GenerationPlannerConfig(
        target_count=11,
        seed=seed,
        cells=cells,
        intent_targets={
            "compare_paths": 2,
            "ask_tuition_fees": 3,
            "ask_major_courses": 3,
            "out_of_scope": 5,
            "no_task": 4,
        },
        dialogue_act_targets={
            "request": 7,
            "question": 6,
            "greeting": 3,
            "thanks": 1,
        },
        structure_targets={
            "short": 8,
            "long": 3,
            "simple": 6,
            "multi_segment": 3,
            "multi_intent": 3,
            "multiple_slots": 5,
            "comparison": 2,
            "social_only": 1,
            "mixed_social_task": 3,
        },
    )


class V2GenerationPlannerTests(unittest.TestCase):
    def test_social_modes_follow_explicit_segment_flags(self):
        modes = ("context_only", "task_only", "social_only", "mixed_social_task", "social_with_context")
        cases = (
            (("no_task",), ("statement",), None, "context_only"),
            (("no_task", "ask_salary"), ("statement", "question"), (False, False), "task_only"),
            (("no_task",), ("thanks",), (True,), "social_only"),
            (("no_task", "ask_salary"), ("greeting", "question"), (True, False), "mixed_social_task"),
            (("ask_salary",), ("question",), None, "task_only"),
            (("no_task", "no_task"), ("thanks", "statement"), (True, False), "social_with_context"),
            (("no_task", "out_of_scope"), ("greeting", "question"), (True, False), "mixed_social_task"),
        )
        for intents, acts, flags, expected in cases:
            with self.subTest(intents=intents, flags=flags):
                cell = PlanCell(
                    1, ARABIC_JORDANIAN, ("neutral",), intents, acts, "short", 0,
                    segment_is_social=flags,
                )
                plan = build_generation_plan(GenerationPlannerConfig(1, 1, (cell,)))
                item = plan.items[0]
                self.assertEqual(item.social_mode, expected)
                expected_flags = flags if flags is not None else (False,) * len(intents)
                self.assertEqual(tuple(s.is_social for s in item.segments), expected_flags)
                manifest = plan.to_manifest_dict()
                saved_cell = manifest["configuration"]["cells"][0]
                saved_segments = manifest["items"][0]["segments"]
                self.assertEqual(saved_cell["segment_is_social"], list(expected_flags))
                self.assertEqual([s["is_social"] for s in saved_segments], list(expected_flags))
                counts = plan.allocations["structure_message_counts"]
                for mode in modes:
                    self.assertEqual(counts[mode], int(mode == expected))

    def test_invalid_social_flags_and_contradictory_modes_are_rejected(self):
        context = PlanCell(1, ENGLISH, ("neutral",), ("no_task",), ("statement",), "short", 0)
        cases = (
            replace(context, segment_is_social=()),
            replace(context, segment_is_social=(True, False)),
            replace(context, segment_is_social=(1,)),
            replace(context, social_mode="social_only"),
            replace(context, segment_is_social=(True,), social_mode="context_only"),
            replace(context, segment_intents=("ask_salary",), segment_is_social=(True,)),
        )
        for cell in cases:
            with self.subTest(cell=cell), self.assertRaises(PlannerConfigurationError):
                build_generation_plan(GenerationPlannerConfig(1, 1, (cell,)))

    def test_social_acts_require_no_task_and_an_explicit_aligned_flag(self):
        for act in ("greeting", "farewell", "thanks", "apology"):
            cell = PlanCell(1, ENGLISH, ("neutral",), ("no_task",), (act,), "short", 0)
            with self.subTest(act=act):
                social = replace(cell, segment_is_social=(True,))
                plan = build_generation_plan(GenerationPlannerConfig(1, 0, (social,)))
                self.assertEqual(plan.items[0].social_mode, "social_only")
                self.assertTrue(plan.items[0].segments[0].is_social)

            for intent in ("no_task", "ask_salary", "out_of_scope"):
                for flags in (None, (False,), (True,)):
                    if intent == "no_task" and flags == (True,):
                        continue
                    invalid = replace(cell, segment_intents=(intent,), segment_is_social=flags)
                    with self.subTest(act=act, intent=intent, flags=flags):
                        with self.assertRaisesRegex(PlannerConfigurationError, act):
                            build_generation_plan(GenerationPlannerConfig(1, 0, (invalid,)))

            # A True on a different no_task segment must not satisfy the requirement.
            misplaced = replace(
                cell, segment_intents=("no_task", "no_task"), dialogue_acts=("statement", act),
                segment_is_social=(True, False),
            )
            with self.subTest(misaligned=act), self.assertRaisesRegex(PlannerConfigurationError, act):
                build_generation_plan(GenerationPlannerConfig(1, 0, (misplaced,)))

    def test_generic_acts_leave_social_status_to_the_explicit_flags(self):
        cases = ((None, "context_only"), ((False,), "context_only"), ((True,), "social_only"))
        for act in ("statement", "other", "unknown"):
            for flags, expected in cases:
                with self.subTest(act=act, flags=flags):
                    cell = PlanCell(
                        1, ENGLISH, ("neutral",), ("no_task",), (act,), "short", 0,
                        segment_is_social=flags,
                    )
                    plan = build_generation_plan(GenerationPlannerConfig(1, 0, (cell,)))
                    self.assertEqual(plan.items[0].social_mode, expected)

    def test_repeated_task_intents_are_multi_segment_but_not_multi_intent(self):
        cell = PlanCell(
            1, ENGLISH, ("neutral",), ("ask_salary", "ask_salary"), ("question", "request"), "long", 2,
        )
        plan = build_generation_plan(GenerationPlannerConfig(1, 0, (cell,)))
        self.assertEqual(plan.allocations["segment_intents"]["ask_salary"], 2)
        self.assertEqual(plan.allocations["structure_message_counts"]["multi_segment"], 1)
        self.assertEqual(plan.allocations["structure_message_counts"]["multi_intent"], 0)
        self.assertFalse(dict(plan.items[0].complexity)["multi_intent"])

    def test_comparison_participant_and_slot_budgets(self):
        base = replace(sample_config().cells[0], count=1)
        for participants, slots in ((2, 2), (3, 3), (2, 4)):
            with self.subTest(participants=participants, slots=slots):
                cell = replace(base, comparison_participant_count=participants, slot_target_count=slots)
                plan = build_generation_plan(GenerationPlannerConfig(1, 1, (cell,)))
                self.assertEqual(plan.items[0].comparison_participant_count, participants)
                self.assertEqual(plan.items[0].slot_target_count, slots)
                self.assertEqual(plan.allocations["comparison_participant_counts"], {str(participants): 1})
                self.assertEqual(plan.allocations["structure_message_counts"]["comparison"], 1)

        invalid = (
            (replace(base, comparison_participant_count=0), "at least two"),
            (replace(base, comparison_participant_count=1), "at least two"),
            (replace(base, comparison_participant_count=3), "cannot exceed"),
            (replace(base, segment_intents=("ask_salary",)), "require compare_paths"),
            (replace(base, segment_intents=("compare_paths", "compare_paths"),
                     dialogue_acts=("request", "request")), "at most one"),
            (replace(base, segment_intents=("compare_paths", "compare_paths"),
                     dialogue_acts=("request", "request"), slot_target_count=4,
                     comparison_participant_count=4), "at most one"),
        )
        for cell, reason in invalid:
            with self.subTest(cell=cell), self.assertRaisesRegex(PlannerConfigurationError, reason):
                build_generation_plan(GenerationPlannerConfig(1, 1, (cell,)))

    def test_ordered_cells_and_positive_integer_counts(self):
        cell = replace(sample_config().cells[0], count=1)
        config = GenerationPlannerConfig(1, 1, (cell,))
        self.assertEqual(build_generation_plan(config), build_generation_plan(replace(config, cells=[cell])))
        for cells in ({cell}, frozenset({cell}), {cell: 1}, "cell"):
            with self.subTest(cells=cells), self.assertRaisesRegex(PlannerConfigurationError, "ordered"):
                build_generation_plan(replace(config, cells=cells))
        for count in (True, False, 0, -1, 1.0, "1", None):
            with self.subTest(count=count):
                with self.assertRaisesRegex(
                    PlannerConfigurationError, r"cells\[0\]\.count must be a positive integer"
                ):
                    build_generation_plan(replace(config, cells=(replace(cell, count=count),)))
                with self.assertRaisesRegex(
                    PlannerConfigurationError, "target_count must be a positive integer"
                ):
                    build_generation_plan(replace(config, target_count=count))

    def test_message_counts_must_fit_sequence_lengths(self):
        cell = replace(sample_config().cells[0], count=1)
        too_many = sys.maxsize + 1
        with self.assertRaisesRegex(PlannerConfigurationError, "target_count exceeds"):
            build_generation_plan(GenerationPlannerConfig(too_many, 0, (cell,)))
        with self.assertRaisesRegex(PlannerConfigurationError, "count exceeds"):
            build_generation_plan(GenerationPlannerConfig(1, 0, (replace(cell, count=too_many),)))

    def test_numeric_inputs_respect_the_active_json_integer_limit(self):
        limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        if not limit:
            self.skipTest("Runtime has no integer string conversion limit")
        first_too_large = 10 ** limit
        largest = first_too_large - 1
        cell = replace(sample_config().cells[0], count=1)
        config = GenerationPlannerConfig(1, largest, (cell,))
        plan = build_generation_plan(config)
        self.assertEqual(json.loads(plan.to_json())["seed"], largest)
        for seed in (first_too_large, 10 ** max(5000, limit)):
            with self.assertRaisesRegex(PlannerConfigurationError, "seed exceeds"):
                build_generation_plan(replace(config, seed=seed))
            with self.assertRaisesRegex(PlannerConfigurationError, "seed exceeds"):
                allocate_intent_targets(13, seed)
        for field in ("slot_target_count", "comparison_participant_count"):
            invalid = replace(cell, **{field: first_too_large})
            with self.subTest(field=field), self.assertRaisesRegex(PlannerConfigurationError, field):
                build_generation_plan(replace(config, cells=(invalid,)))
        with self.assertRaisesRegex(PlannerConfigurationError, "segment_target_count exceeds"):
            allocate_intent_targets(first_too_large, 0)

    def test_same_seed_and_configuration_produce_identical_plan_and_manifest(self):
        first = build_generation_plan(sample_config(seed=17))
        second = build_generation_plan(sample_config(seed=17))
        self.assertEqual(first, second)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.plan_sha256, second.plan_sha256)

    def test_different_seeds_change_randomized_order_without_changing_targets(self):
        first = build_generation_plan(sample_config(seed=17))
        second = build_generation_plan(sample_config(seed=29))

        def specifications(plan):
            return [replace(item, plan_item_id="", sequence=0) for item in plan.items]

        first_items = specifications(first)
        second_items = specifications(second)
        self.assertNotEqual(first_items, second_items)
        self.assertCountEqual(first_items, second_items)
        self.assertEqual(first.allocations, second.allocations)

    def test_exact_message_segment_and_intent_target_accounting(self):
        plan = build_generation_plan(sample_config())
        manifest = plan.to_manifest_dict()
        self.assertEqual(len(plan.items), 11)
        self.assertEqual(plan.target_count, 11)
        self.assertEqual(plan.allocations["total_segments"], 17)
        intent_counts = plan.allocations["segment_intents"]
        self.assertEqual(intent_counts["compare_paths"], 2)
        self.assertEqual(intent_counts["no_task"], 4)
        self.assertEqual(intent_counts["out_of_scope"], 5)
        self.assertEqual(set(intent_counts), {intent.value for intent in IntentTypeV2})
        self.assertEqual(sum(intent_counts.values()), 17)
        self.assertEqual(manifest["target_count"], 11)

    def test_balanced_intent_allocator_covers_all_thirteen_v2_intents(self):
        first = allocate_intent_targets(29, seed=7)
        second = allocate_intent_targets(29, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 13)
        self.assertEqual(sum(first.values()), 29)
        self.assertLessEqual(max(first.values()) - min(first.values()), 1)
        self.assertEqual(
            set(first),
            {intent.value for intent in IntentTypeV2},
        )

    def test_valid_taxonomies_and_arabizi_language_script_compatibility(self):
        profile = validate_message_profile(ARABIZI_UNKNOWN_DIALECT)
        self.assertEqual(profile.language, "arabic")
        self.assertEqual(profile.dialect, "unknown")
        self.assertEqual(profile.script_style, "latin_script")
        self.assertEqual(profile.orthography, "arabizi")
        latin_code_switch = validate_message_profile(
            MessageProfile("mixed", "unknown", "latin_script", "mixed")
        )
        self.assertEqual(latin_code_switch.orthography, "mixed")
        self.assertEqual(
            build_generation_plan(sample_config()).allocations["message_dimensions"]["language"],
            {"arabic": 3, "english": 5, "mixed": 3},
        )

    def test_incompatible_profiles_are_rejected(self):
        invalid_profiles = (
            MessageProfile("arabic", "not_applicable", "arabic_script", "informal_arabic"),
            MessageProfile("arabic", "unknown", "latin_script", "informal_arabic"),
            MessageProfile("arabic", "unknown", "arabic_script", "arabizi"),
            MessageProfile("english", "jordanian", "latin_script", "standard_english"),
            MessageProfile("mixed", "not_applicable", "mixed_arabic_latin", "mixed"),
        )
        for profile in invalid_profiles:
            with self.subTest(profile=profile):
                with self.assertRaises(PlannerConfigurationError):
                    validate_message_profile(profile)

    def test_unknown_dialect_is_a_valid_outcome(self):
        plan = build_generation_plan(sample_config())
        self.assertEqual(plan.allocations["message_dimensions"]["dialect"]["unknown"], 4)
        self.assertCountEqual(
            [item.profile for item in plan.items if item.profile.dialect == "unknown"],
            [MIXED, MIXED, MIXED, ARABIZI_UNKNOWN_DIALECT],
        )

    def test_valid_linguistic_profiles_preserve_supplied_evidence(self):
        cases = (
            ("arabic", "unknown", "arabic_script", "mixed"),
            ("arabic", "unknown", "arabic_script", "other"),
            ("arabic", "unknown", "latin_script", "other"),
            ("arabic", "unknown", "mixed_arabic_latin", "other"),
            ("arabic", "msa", "arabic_script", "standard_arabic"),
            ("arabic", "mixed_dialect", "arabic_script", "informal_arabic"),
            ("arabic", "unknown", "latin_script", "arabizi"),
            ("arabic", "unknown", "unknown", "informal_arabic"),
            ("arabic", "other", "mixed_arabic_latin", "mixed"),
            ("english", "not_applicable", "latin_script", "standard_english"),
            ("english", "not_applicable", "latin_script", "other"),
            ("english", "not_applicable", "unknown", "unknown"),
            ("mixed", "unknown", "latin_script", "mixed"),
            ("mixed", "unknown", "latin_script", "other"),
            ("mixed", "jordanian", "mixed_arabic_latin", "mixed"),
            ("mixed", "unknown", "arabic_script", "unknown"),
            ("other", "not_applicable", "latin_script", "other"),
            ("other", "unknown", "arabic_script", "other"),
            ("other", "unknown", "latin_script", "mixed"),
            ("other", "other", "other", "unknown"),
            ("other", "unknown", "unknown", "other"),
            ("unknown", "unknown", "unknown", "unknown"),
            ("unknown", "unknown", "latin_script", "unknown"),
            ("unknown", "unknown", "unknown", "standard_english"),
            ("unknown", "unknown", "arabic_script", "informal_arabic"),
            ("unknown", "unknown", "other", "other"),
        )
        for values in cases:
            with self.subTest(values=values):
                profile = MessageProfile(*values)
                self.assertEqual(validate_message_profile(profile), profile)

    def test_invalid_linguistic_profiles_across_language_branches(self):
        cases = (
            ("arabic", "unknown", "unknown", "arabizi"),
            ("arabic", "unknown", "latin_script", "standard_english"),
            ("english", "unknown", "latin_script", "standard_english"),
            ("english", "unknown", "latin_script", "other"),
            ("english", "not_applicable", "arabic_script", "other"),
            ("arabic", "not_applicable", "arabic_script", "other"),
            ("arabic", "unknown", "other", "other"),
            ("english", "not_applicable", "arabic_script", "unknown"),
            ("english", "not_applicable", "latin_script", "arabizi"),
            ("mixed", "unknown", "latin_script", "arabizi"),
            ("mixed", "unknown", "other", "mixed"),
            ("other", "msa", "latin_script", "other"),
            ("other", "not_applicable", "latin_script", "standard_english"),
            ("unknown", "unknown", "latin_script", "arabizi"),
            ("unknown", "unknown", "latin_script", "standard_arabic"),
            ("unknown", "unknown", "latin_script", "informal_arabic"),
            ("unknown", "unknown", "arabic_script", "standard_english"),
            ("unknown", "unknown", "other", "standard_english"),
            ("unknown", "jordanian", "unknown", "unknown"),
            ("unknown", "unknown", "invalid_script", "unknown"),
        )
        for values in cases:
            with self.subTest(values=values), self.assertRaises(PlannerConfigurationError):
                validate_message_profile(MessageProfile(*values))

    def test_unknown_language_preserves_partial_evidence_and_rejects_script_conflicts(self):
        for dialect in ("unknown", "other", "not_applicable"):
            for orthography, compatible, conflicting in (
                ("standard_arabic", "arabic_script", "latin_script"),
                ("informal_arabic", "arabic_script", "latin_script"),
                ("standard_english", "latin_script", "arabic_script"),
            ):
                with self.subTest(dialect=dialect, orthography=orthography):
                    for script in (compatible, "unknown"):
                        profile = MessageProfile("unknown", dialect, script, orthography)
                        self.assertEqual(validate_message_profile(profile), profile)
                    with self.assertRaises(PlannerConfigurationError):
                        validate_message_profile(MessageProfile("unknown", dialect, conflicting, orthography))

    def test_impossible_count_and_structure_configurations_are_rejected(self):
        base = sample_config()
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(
                GenerationPlannerConfig(target_count=12, seed=1, cells=base.cells)
            )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(
                GenerationPlannerConfig(
                    target_count=11,
                    seed=1,
                    cells=base.cells,
                    intent_targets={"compare_paths": 1},
                )
            )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(
                GenerationPlannerConfig(
                    target_count=11,
                    seed=1,
                    cells=base.cells,
                    structure_targets={"comparison": 3},
                )
            )

    def test_contradictory_comparison_and_social_cells_are_rejected(self):
        bad_comparison = PlanCell(
            count=1,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral",),
            segment_intents=("compare_paths",),
            dialogue_acts=("request",),
            length_class="short",
            slot_target_count=1,
            comparison_participant_count=1,
        )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(GenerationPlannerConfig(1, 1, (bad_comparison,)))

        bad_social = PlanCell(
            count=1,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral",),
            segment_intents=("ask_salary",),
            dialogue_acts=("question",),
            length_class="short",
            slot_target_count=1,
            social_mode="social_only",
        )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(GenerationPlannerConfig(1, 1, (bad_social,)))

    def test_multi_label_emotion_and_complexity_targets_are_accounted(self):
        plan = build_generation_plan(sample_config())
        emotion_counts = plan.allocations["emotion_message_counts"]
        self.assertEqual(emotion_counts["excitement"], 3)
        self.assertEqual(emotion_counts["anxiety"], 3)
        structure = plan.allocations["structure_message_counts"]
        self.assertEqual(structure["long"], 3)
        self.assertEqual(structure["multi_segment"], 3)
        self.assertEqual(structure["multi_intent"], 3)
        self.assertEqual(structure["multiple_slots"], 5)
        self.assertEqual(structure["comparison"], 2)
        self.assertEqual(structure["social_only"], 1)
        self.assertEqual(structure["mixed_social_task"], 3)

    def test_invalid_taxonomy_and_incompatible_multilabel_emotions_are_rejected(self):
        invalid_intent = PlanCell(
            count=1,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral",),
            segment_intents=("intent_not_in_v2",),
            dialogue_acts=("question",),
            length_class="short",
            slot_target_count=0,
        )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(GenerationPlannerConfig(1, 1, (invalid_intent,)))

        invalid_emotion = PlanCell(
            count=1,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral", "excitement"),
            segment_intents=("ask_salary",),
            dialogue_acts=("question",),
            length_class="short",
            slot_target_count=0,
        )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(GenerationPlannerConfig(1, 1, (invalid_emotion,)))

        invalid_act = PlanCell(
            count=1,
            profile=ARABIC_JORDANIAN,
            emotion_labels=("neutral",),
            segment_intents=("ask_salary",),
            dialogue_acts=("act_not_in_v2",),
            length_class="short",
            slot_target_count=0,
        )
        with self.assertRaises(PlannerConfigurationError):
            build_generation_plan(GenerationPlannerConfig(1, 1, (invalid_act,)))

    def test_empty_duplicate_and_exclusive_emotions_are_rejected(self):
        base = replace(sample_config().cells[0], count=1)
        for emotions in (
            (), ("anxiety", "anxiety"), ("unknown", "anxiety"), ("anxiety", "unknown"),
            ("neutral", "unknown"), ("unknown", "neutral"),
        ):
            cell = replace(base, emotion_labels=emotions)
            with self.subTest(emotions=emotions), self.assertRaises(PlannerConfigurationError):
                build_generation_plan(GenerationPlannerConfig(1, 0, (cell,)))
        single = replace(base, emotion_labels=("unknown",))
        plan = build_generation_plan(GenerationPlannerConfig(1, 0, (single,)))
        self.assertEqual(plan.items[0].emotion_labels, ("unknown",))

    def test_manifest_snapshots_and_plan_are_isolated_from_mutation(self):
        plan = build_generation_plan(sample_config())
        original_json = plan.to_json()
        original_digest = plan.plan_sha256
        original = json.loads(original_json)
        exported = plan.to_manifest_dict()
        independent = plan.to_manifest_dict()
        exported["allocations"]["segment_intents"]["no_task"] = 999
        exported["configuration"]["cells"][0]["message_profile"]["language"] = "unknown"
        exported["configuration"]["cells"][0]["segment_intents"].append("no_task")
        exported["items"][0]["segments"].clear()
        item = plan.items[0].to_dict()
        item["segments"][0]["intent"] = "modified"
        item["message_profile"].clear()
        item["emotion_labels"].clear()
        item["complexity"].clear()
        self.assertEqual(independent, original)
        self.assertEqual(plan.items[0].to_dict(), original["items"][0])

        with self.assertRaises(TypeError):
            plan.configuration["seed"] = 999
        with self.assertRaises(TypeError):
            plan.configuration["cells"][0]["segment_intents"][0] = "no_task"
        with self.assertRaises(TypeError):
            plan.configuration["cells"][0]["message_profile"]["language"] = "unknown"
        with self.assertRaises(TypeError):
            plan.allocations["total_segments"] = 999
        with self.assertRaises(TypeError):
            plan.allocations["segment_intents"]["no_task"] = 999

        self.assertEqual([item.to_dict() for item in plan.items], original["items"])
        self.assertEqual(plan.to_json(), original_json)
        self.assertEqual(plan.plan_sha256, original_digest)
        self.assertEqual(plan.to_manifest_dict(), original)

    def test_manifest_serialization_and_digest_are_reproducible(self):
        plan = build_generation_plan(sample_config(seed=88))
        manifest = json.loads(plan.to_json())
        self.assertIn("python_version", manifest["runtime"])
        self.assertEqual(
            manifest["runtime"]["randomizer"],
            "python.random.Random.shuffle",
        )

        def canonical(value):
            return json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )

        self.assertEqual(plan.to_json(), canonical(manifest))
        digest = manifest.pop("plan_sha256")
        expected = hashlib.sha256(canonical(manifest).encode("utf-8")).hexdigest()
        self.assertEqual(digest, expected)
        self.assertEqual(plan.plan_sha256, digest)
        self.assertEqual(plan.to_json(), build_generation_plan(sample_config(seed=88)).to_json())
        self.assertNotIn("text", manifest["items"][0])
        self.assertTrue(manifest["items"][0]["plan_item_id"].startswith("plan-item-"))


if __name__ == "__main__":
    unittest.main()
