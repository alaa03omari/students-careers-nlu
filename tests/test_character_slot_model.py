import unittest
from itertools import product
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from src.models.arabert_data import SLOT_LABELS, SLOT_TO_ID
from src.models.character_bio import decode_character_bio
from src.models.character_slot_model import (
    IGNORE_INDEX,
    MAX_ABS_LOGIT,
    PAD,
    UNK,
    CharacterSlotModel,
    build_character_vocabulary,
    decode_character_logits,
    encode_character_targets,
)


class FakeEncoder(nn.Module):
    def __init__(self, hidden_size=768):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = nn.Embedding(16, hidden_size)
        self.dropout = nn.Dropout(0.5)
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def slot(name, text, start, end):
    return {"name": name, "value": text[start:end], "start": start, "end": end}


class VocabularyAndTargetsTests(unittest.TestCase):
    def test_training_vocabulary_is_deterministic_capped_and_unknown_is_reserved(self):
        text = "".join(chr(index) for index in range(0x400, 0x400 + 512))
        vocabulary = build_character_vocabulary([text, "aa"])
        self.assertEqual(vocabulary, build_character_vocabulary(["aa", text]))
        self.assertEqual(len(vocabulary), 512)
        self.assertEqual((vocabulary[PAD], vocabulary[UNK]), (0, 1))
        self.assertEqual(vocabulary["a"], 2)
        self.assertNotIn(chr(0x400 + 511), vocabulary)
        self.assertEqual(vocabulary.get("🎓", vocabulary[UNK]), 1)

    def test_invalid_training_texts_are_rejected(self):
        for texts in ([], "abc", [123], ["a" * 513]):
            with self.subTest(texts=texts):
                with self.assertRaises(ValueError):
                    build_character_vocabulary(texts)

    def test_targets_use_existing_character_bio_and_ignore_only_padding(self):
        texts = ["وقطاع", "a b"]
        slots = [[slot("industry", texts[0], 1, 5)], [slot("job_title", texts[1], 0, 3)]]
        targets, mask = encode_character_targets(texts, slots)
        self.assertEqual(targets.tolist(), [
            [SLOT_TO_ID["O"], SLOT_TO_ID["B-industry"]] + [SLOT_TO_ID["I-industry"]] * 3,
            [SLOT_TO_ID["B-job_title"], SLOT_TO_ID["I-job_title"], SLOT_TO_ID["I-job_title"],
             IGNORE_INDEX, IGNORE_INDEX],
        ])
        self.assertEqual(mask.tolist(), [[True] * 5, [True, True, True, False, False]])
        with self.assertRaises(ValueError):
            encode_character_targets(texts, [slots[0]])

    def test_target_builder_rejects_bad_slots_without_coercion(self):
        with self.assertRaises(ValueError):
            encode_character_targets(["a"], [[{"name": "major", "value": "a", "start": False, "end": 1}]])


class CharacterSlotModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.encoder = FakeEncoder()
        self.model = CharacterSlotModel(self.encoder, build_character_vocabulary(["وقطاع ab"]))
        self.texts = ["وقطاع", "a 🎓"]
        self.input_ids = torch.tensor([[1, 2, 3, 0], [1, 4, 5, 0]])
        self.attention = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])
        self.offsets = [[(0, 0), (0, 5), (0, 0), (0, 0)],
                        [(0, 0), (0, 1), (2, 3), (0, 0)]]
        self.special = [[1, 0, 1, 1], [1, 0, 0, 1]]

    def forward(self):
        return self.model(self.texts, self.input_ids, self.attention, self.offsets, self.special)

    def test_shapes_padding_unknown_and_uncovered_character_features(self):
        captured = {}
        hooks = [
            self.model.character_embedding.register_forward_pre_hook(
                lambda module, args: captured.update(characters=args[0].detach().clone())),
            self.model.position_embedding.register_forward_pre_hook(
                lambda module, args: captured.update(positions=args[0].detach().clone())),
            self.model.head[0].register_forward_pre_hook(
                lambda module, args: captured.update(features=args[0].detach().clone())),
        ]
        try:
            logits, mask = self.forward()
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(tuple(logits.shape), (2, 5, 17))
        self.assertEqual(tuple(captured["features"].shape), (2, 5, 817))
        self.assertEqual(mask.tolist(), [[True] * 5, [True, True, True, False, False]])
        self.assertEqual(captured["characters"][1].tolist()[2:], [1, 0, 0])
        self.assertEqual(captured["positions"].tolist(), [[0, 1, 2, 3, 4], [0, 32, 0, 33, 33]])
        self.assertEqual(captured["features"][1, :, -1].tolist(), [1, 0, 1, 0, 0])
        self.assertTrue(torch.equal(
            captured["features"][0, :, :768],
            self.encoder.embedding.weight[2].detach().expand(5, -1),
        ))
        self.assertTrue(torch.equal(captured["features"][1, 0, :768],
                                    self.encoder.embedding.weight[4].detach()))
        self.assertTrue(torch.equal(captured["features"][1, 1, :768],
                                    self.model.uncovered_embedding.detach()))
        self.assertTrue(torch.equal(captured["features"][1, 2, :768],
                                    self.encoder.embedding.weight[5].detach()))
        self.assertTrue(torch.equal(logits[1, 3:], torch.zeros_like(logits[1, 3:])))
        with self.assertRaises(TypeError):
            self.model.vocabulary["🎓"] = 2

    def test_head_receives_gradients_encoder_is_frozen_and_remains_in_eval(self):
        self.model.train()
        self.assertTrue(self.model.head.training)
        self.assertFalse(self.encoder.training)
        logits, mask = self.forward()
        targets, target_mask = encode_character_targets(
            self.texts, [[slot("industry", self.texts[0], 1, 5)], []]
        )
        self.assertTrue(torch.equal(mask, target_mask))
        F.cross_entropy(logits.reshape(-1, 17), targets.reshape(-1), ignore_index=IGNORE_INDEX).backward()
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad
                            for parameter in self.encoder.parameters()))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in self.model.head.parameters()))
        self.assertGreater(self.model.head[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.character_embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.position_embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.uncovered_embedding.grad.abs().sum().item(), 0)
        self.assertEqual(self.model.character_embedding.weight.grad[0].abs().sum().item(), 0)
        self.assertEqual(self.model.position_embedding.weight.grad[33].abs().sum().item(), 0)
        self.encoder.train()
        self.forward()
        self.assertFalse(self.encoder.training)

    def test_freezing_clears_preexisting_encoder_gradients(self):
        encoder = FakeEncoder()
        for parameter in encoder.parameters():
            parameter.grad = torch.ones_like(parameter)
        model = CharacterSlotModel(encoder, build_character_vocabulary(["a"]))
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad
                            for parameter in model.encoder.parameters()))
        self.assertFalse(model.encoder.training)

    def test_parent_train_never_switches_encoder_to_training_mode(self):
        class TrackingEncoder(FakeEncoder):
            def __init__(self):
                super().__init__()
                self.modes = []

            def train(self, mode=True):
                self.modes.append(mode)
                return super().train(mode)

        encoder = TrackingEncoder()
        model = CharacterSlotModel(encoder, build_character_vocabulary(["a"]))
        parent = nn.Sequential(model)
        encoder.modes.clear()
        for mode in (True, False, True):
            parent.train(mode)
            self.assertEqual(model.training, mode)
            self.assertEqual(model.head.training, mode)
            self.assertEqual(model.character_embedding.training, mode)
            self.assertFalse(encoder.training)
        self.assertNotIn(True, encoder.modes)
        with self.assertRaises(ValueError):
            model.train(1)

    def test_unknown_token_offset_and_multiword_english_alignment(self):
        text = "software engineer"
        features = {}
        hook = self.model.head[0].register_forward_pre_hook(
            lambda module, args: features.update(value=args[0].detach().clone()))
        try:
            logits, mask = self.model(
                [text], torch.tensor([[1, 7, 8, 3, 0]]), torch.tensor([[1, 1, 1, 1, 0]]),
                [[(0, 0), (0, 8), (9, 17), (0, 0), (0, 0)]], [[1, 0, 0, 1, 1]],
            )
        finally:
            hook.remove()
        self.assertEqual(tuple(logits.shape), (1, 17, 17))
        self.assertTrue(mask.all())
        aligned = features["value"][0, :, :768]
        self.assertTrue(torch.equal(aligned[:8], self.encoder.embedding.weight[7].detach().expand(8, -1)))
        self.assertTrue(torch.equal(aligned[8], self.model.uncovered_embedding.detach()))
        self.assertTrue(torch.equal(aligned[9:], self.encoder.embedding.weight[8].detach().expand(8, -1)))
        targets, target_mask = encode_character_targets([text], [[slot("job_title", text, 0, 17)]])
        self.assertTrue(torch.equal(mask, target_mask))
        self.assertEqual(targets[0].tolist(),
                         [SLOT_TO_ID["B-job_title"]] + [SLOT_TO_ID["I-job_title"]] * 16)

    def test_exact_limits_and_within_token_position_clipping(self):
        positions = {}
        hook = self.model.position_embedding.register_forward_pre_hook(
            lambda module, args: positions.update(value=args[0].detach().clone()))
        try:
            text = "a" * 512
            logits, mask = self.model(
                [text], torch.tensor([[1] + [0] * 127]), torch.tensor([[1] + [0] * 127]),
                [[(0, 512)] + [(0, 0)] * 127], [[0] + [1] * 127],
            )
        finally:
            hook.remove()
        self.assertEqual(tuple(logits.shape), (1, 512, 17))
        self.assertTrue(mask.all())
        self.assertEqual(positions["value"][0, :33].tolist(), list(range(32)) + [31])
        calls = self.encoder.calls
        with self.assertRaises(ValueError):
            self.model(["a" * 513], torch.tensor([[1]]), torch.tensor([[1]]), [[(0, 513)]], [[0]])
        with self.assertRaises(ValueError):
            self.model(["a"], torch.zeros((1, 129), dtype=torch.long),
                       torch.tensor([[0] * 128 + [1]]),
                       [[(0, 0)] * 128 + [(0, 1)]], [[1] * 128 + [0]])
        self.assertEqual(self.encoder.calls, calls)

    def test_invalid_metadata_and_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            self.model(self.texts, self.input_ids, self.attention, self.offsets, [[1], [1]])
        bad_offsets = [[(0, 0), (2, 5), (1, 2), (0, 0)], self.offsets[1]]
        bad_special = [[1, 0, 0, 1], self.special[1]]
        with self.assertRaises(ValueError):
            self.model(self.texts, self.input_ids, self.attention, bad_offsets, bad_special)
        with self.assertRaises(ValueError):
            self.model(self.texts, self.input_ids, self.attention.float(), self.offsets, self.special)
        with self.assertRaises(ValueError):
            self.model(self.texts, self.input_ids[:, :3], self.attention, self.offsets, self.special)
        self.assertEqual(self.encoder.calls, 0)

    def test_invalid_encoder_vocabulary_and_label_map_rejected(self):
        vocabulary = build_character_vocabulary(["ab"])
        with self.assertRaises(ValueError):
            CharacterSlotModel(FakeEncoder(32), vocabulary)
        for invalid in (
            {PAD: 0, UNK: 1, "a": True},
            {PAD: 0, UNK: 1, "a": 3},
            {PAD: 0, UNK: 1, "ab": 2},
            {PAD: 1, UNK: 0},
        ):
            with self.subTest(vocabulary=invalid), self.assertRaises(ValueError):
                CharacterSlotModel(FakeEncoder(), invalid)
        bad_labels = dict(SLOT_TO_ID)
        bad_labels["O"] = 1
        with self.assertRaises(ValueError):
            CharacterSlotModel(FakeEncoder(), vocabulary, bad_labels)
        bad_labels = dict(SLOT_TO_ID)
        bad_labels["O"] = False
        with self.assertRaises(ValueError):
            CharacterSlotModel(FakeEncoder(), vocabulary, bad_labels)

    def test_bad_encoder_output_rejected(self):
        class BadEncoder(FakeEncoder):
            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=torch.zeros((2, 4, 32)))

        model = CharacterSlotModel(BadEncoder(), build_character_vocabulary(["a"]))
        with self.assertRaisesRegex(ValueError, "Encoder output"):
            model(self.texts, self.input_ids, self.attention, self.offsets, self.special)


class ConstrainedDecodingTests(unittest.TestCase):
    def test_exact_adjacent_and_repeated_slots_with_padding(self):
        text = "ab cd"
        logits = torch.full((2, 6, 17), -10.0)
        for index, label in enumerate(["B-major", "I-major", "O", "B-major", "B-major"]):
            logits[0, index, SLOT_TO_ID[label]] = 10
        logits[1, 0, SLOT_TO_ID["O"]] = 10
        logits[:, 5] = 10000
        mask = torch.tensor([[True] * 5 + [False], [True] + [False] * 5])
        result = decode_character_logits([text, "x"], logits, mask)
        self.assertEqual(result, [[slot("major", text, 0, 2), slot("major", text, 3, 4),
                                  slot("major", text, 4, 5)], []])
        for item in result[0]:
            self.assertEqual(item["value"], text[item["start"]:item["end"]])

    def test_viterbi_uses_best_legal_sequence_not_independent_argmax(self):
        logits = torch.full((1, 2, 17), -100.0)
        logits[0, 0, SLOT_TO_ID["B-major"]] = 8
        logits[0, 0, SLOT_TO_ID["B-city"]] = 7
        logits[0, 1, SLOT_TO_ID["I-city"]] = 8
        logits[0, 1, SLOT_TO_ID["B-city"]] = 0
        logits[0, 1, SLOT_TO_ID["I-major"]] = 0
        self.assertEqual(decode_character_logits(["ab"], logits, torch.ones((1, 2), dtype=torch.bool)),
                         [[slot("city", "ab", 0, 2)]])

    def test_invalid_i_at_start_is_not_selected_and_ties_are_stable(self):
        logits = torch.zeros((1, 2, 17))
        logits[0, 0, SLOT_TO_ID["I-major"]] = 100
        logits[0, 1, SLOT_TO_ID["O"]] = 1
        mask = torch.ones((1, 2), dtype=torch.bool)
        self.assertEqual(decode_character_logits(["ab"], logits, mask), [[]])
        for _ in range(3):
            self.assertEqual(decode_character_logits(["ab"], torch.zeros_like(logits), mask), [[]])

    def test_equal_predecessor_scores_choose_lowest_label_id(self):
        begin_labels = [label for label in SLOT_LABELS if label.startswith("B-")]
        logits = torch.full((1, 2, 17), -10.0)
        logits[0, 0, SLOT_TO_ID[begin_labels[0]]] = 5
        logits[0, 0, SLOT_TO_ID[begin_labels[1]]] = 5
        logits[0, 1, SLOT_TO_ID["O"]] = 5
        mask = torch.ones((1, 2), dtype=torch.bool)
        expected = [[slot(begin_labels[0][2:], "ab", 0, 1)]]
        for _ in range(3):
            self.assertEqual(decode_character_logits(["ab"], logits, mask), expected)

    def test_nonfinite_values_are_rejected_even_in_padding(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for position in (0, 1):
                with self.subTest(value=value, position=position):
                    logits = torch.zeros((1, 2, 17))
                    logits[0, position, 0] = value
                    with self.assertRaisesRegex(ValueError, "finite"):
                        decode_character_logits(["a"], logits, torch.tensor([[True, False]]))

    def test_extreme_illegal_initial_i_logit_is_rejected(self):
        logits = torch.zeros((1, 1, 17), dtype=torch.float64)
        logits[0, 0, SLOT_TO_ID["B-major"]] = 1
        logits[0, 0, SLOT_TO_ID["I-major"]] = 1e300
        with self.assertRaisesRegex(ValueError, "safe range"):
            decode_character_logits(["a"], logits, torch.ones((1, 1), dtype=torch.bool))

    def test_safe_logit_boundaries_and_illegal_i_do_not_hide_valid_scores(self):
        logits = torch.zeros((1, 2, 17), dtype=torch.float64)
        logits[0, 0, SLOT_TO_ID["B-major"]] = 1e-12
        mask = torch.tensor([[True, False]])
        for value in (MAX_ABS_LOGIT, -MAX_ABS_LOGIT):
            with self.subTest(value=value):
                logits[0, 0, SLOT_TO_ID["I-major"]] = value
                self.assertEqual(decode_character_logits(["a"], logits, mask),
                                 [[slot("major", "a", 0, 1)]])
        for position in (0, 1):
            for value in (MAX_ABS_LOGIT + 1, -MAX_ABS_LOGIT - 1):
                with self.subTest(position=position, value=value):
                    logits = torch.zeros((1, 2, 17), dtype=torch.float64)
                    logits[0, position, 0] = value
                    with self.assertRaisesRegex(ValueError, "safe range"):
                        decode_character_logits(["a"], logits, mask)

    def test_mask_and_shape_validation(self):
        for logits, mask in (
            (torch.zeros((1, 2, 16)), torch.tensor([[True, False]])),
            (torch.zeros((1, 2, 17)), torch.tensor([[False, True]])),
            (torch.zeros((1, 2, 17)), torch.tensor([[1, 0]])),
            (torch.zeros((1, 2, 17)), torch.tensor([[True]])),
            (torch.zeros((1, 513, 17)), torch.zeros((1, 513), dtype=torch.bool)),
        ):
            with self.subTest(shape=logits.shape, mask=mask), self.assertRaises(ValueError):
                decode_character_logits(["a"], logits, mask)

    def test_whitespace_only_entities_are_excluded_during_decoding(self):
        for text in (" ", "\t \n"):
            logits = torch.full((1, len(text), 17), -10.0)
            logits[0, 0, SLOT_TO_ID["B-major"]] = 10
            logits[0, 1:, SLOT_TO_ID["I-major"]] = 10
            self.assertEqual(decode_character_logits([text], logits, torch.ones((1, len(text)), dtype=torch.bool)),
                             [[]])

    def test_whitespace_only_candidate_is_not_trimmed_or_extended(self):
        logits = torch.full((1, 2, 17), -100.0)
        logits[0, 0, SLOT_TO_ID["B-major"]] = 10
        logits[0, 0, SLOT_TO_ID["O"]] = 0
        logits[0, 1, SLOT_TO_ID["O"]] = 10
        self.assertEqual(decode_character_logits([" a"], logits, torch.ones((1, 2), dtype=torch.bool)), [[]])

    def test_valid_whitespace_and_multiword_entities_are_not_trimmed(self):
        for text in (" a ", "software engineer"):
            with self.subTest(text=text):
                logits = torch.full((1, len(text), 17), -10.0)
                logits[0, 0, SLOT_TO_ID["B-job_title"]] = 10
                logits[0, 1:, SLOT_TO_ID["I-job_title"]] = 10
                result = decode_character_logits([text], logits, torch.ones((1, len(text)), dtype=torch.bool))
                self.assertEqual(result, [[slot("job_title", text, 0, len(text))]])
                self.assertEqual(result[0][0]["value"], text[result[0][0]["start"]:result[0][0]["end"]])

    def test_whitespace_constrained_viterbi_matches_exhaustive_search(self):
        generator = torch.Generator().manual_seed(19)
        for text in (" a", "a ", "  ", "ab"):
            with self.subTest(text=text):
                logits = torch.randn((1, len(text), 17), generator=generator, dtype=torch.float64)
                best_score = float("-inf")
                expected = None
                for path in product(range(len(SLOT_LABELS)), repeat=len(text)):
                    try:
                        decoded = decode_character_bio(text, [SLOT_LABELS[index] for index in path])
                    except ValueError:
                        continue
                    score = sum(logits[0, index, label].item() for index, label in enumerate(path))
                    if score > best_score:
                        best_score = score
                        expected = decoded
                self.assertEqual(
                    decode_character_logits([text], logits, torch.ones((1, len(text)), dtype=torch.bool)),
                    [expected],
                )

    def test_label_count_and_empty_text(self):
        self.assertEqual(len(SLOT_LABELS), 17)
        self.assertEqual(decode_character_logits([""], torch.zeros((1, 0, 17)),
                                                 torch.zeros((1, 0), dtype=torch.bool)), [[]])

    def test_all_label_ids_match_existing_project_order(self):
        expected = [
            "O", "B-major", "I-major", "B-university", "I-university", "B-city", "I-city",
            "B-job_title", "I-job_title", "B-degree_level", "I-degree_level",
            "B-admission_year", "I-admission_year", "B-country", "I-country",
            "B-industry", "I-industry",
        ]
        self.assertEqual(SLOT_LABELS, expected)
        self.assertEqual(SLOT_TO_ID, {label: index for index, label in enumerate(expected)})


if __name__ == "__main__":
    unittest.main()
