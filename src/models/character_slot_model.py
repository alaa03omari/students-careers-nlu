"""Isolated character-level slot head over a frozen AraBERT-compatible encoder.

The caller supplies normalized training texts to build the vocabulary and is
responsible for their provenance. Future integration must persist the exact
vocabulary alongside its checkpoint. This module never loads data or weights.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import torch
from torch import nn

from src.models.arabert_data import SLOT_LABELS, SLOT_TO_ID
from src.models.character_bio import (
    MAX_CHARACTERS,
    MAX_TOKENS,
    build_character_bio,
    decode_character_bio,
    map_characters,
)


PAD = "<PAD>"
UNK = "<UNK>"
MAX_VOCABULARY = 512
HIDDEN_SIZE = 768
POSITION_UNCOVERED = 32
POSITION_PADDING = 33
IGNORE_INDEX = -100
MAX_ABS_LOGIT = 1_000_000.0


def build_character_vocabulary(training_texts):
    """Build a deterministic, at-most-512-entry vocabulary from training texts.

    The caller must pass training texts only. Ties are ordered by code point;
    characters outside the resulting vocabulary are encoded as UNK.
    """
    if isinstance(training_texts, (str, bytes)) or not isinstance(training_texts, Sequence):
        raise ValueError("Training texts must be a sequence of strings")
    if not training_texts:
        raise ValueError("At least one training text is required")
    counts = Counter()
    for text in training_texts:
        map_characters(text, [], [], [])
        counts.update(text)
    characters = sorted(counts, key=lambda character: (-counts[character], ord(character)))
    vocabulary = {PAD: 0, UNK: 1}
    vocabulary.update(
        (character, index)
        for index, character in enumerate(characters[:MAX_VOCABULARY - 2], start=2)
    )
    return vocabulary


def _validate_vocabulary(vocabulary):
    if not isinstance(vocabulary, Mapping):
        raise ValueError("Vocabulary must be a mapping")
    if not 2 <= len(vocabulary) <= MAX_VOCABULARY:
        raise ValueError("Vocabulary size must be between 2 and 512")
    if vocabulary.get(PAD) != 0 or vocabulary.get(UNK) != 1:
        raise ValueError("Vocabulary must reserve PAD=0 and UNK=1")
    if any(type(index) is not int for index in vocabulary.values()):
        raise ValueError("Vocabulary IDs must be integers")
    if set(vocabulary.values()) != set(range(len(vocabulary))):
        raise ValueError("Vocabulary IDs must be unique and contiguous")
    if any(type(key) is not str or len(key) != 1 for key in vocabulary if key not in (PAD, UNK)):
        raise ValueError("Vocabulary entries must be single code points")


def _validate_label_map(label_to_id):
    if not isinstance(label_to_id, Mapping):
        raise ValueError("Label map must be a mapping")
    if any(type(index) is not int for index in label_to_id.values()) or dict(label_to_id) != SLOT_TO_ID:
        raise ValueError("Label map must match the canonical 17 BIO labels and IDs")


def encode_character_targets(texts, slots_batch):
    """Return canonical BIO target IDs and mask, with padding set to -100."""
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or not texts:
        raise ValueError("Texts must be a nonempty sequence")
    if not isinstance(slots_batch, Sequence) or len(slots_batch) != len(texts):
        raise ValueError("There must be one slot sequence per text")
    labels = [build_character_bio(text, slots) for text, slots in zip(texts, slots_batch)]
    width = max(map(len, texts))
    targets = torch.full((len(texts), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(texts), width), dtype=torch.bool)
    for row, row_labels in enumerate(labels):
        length = len(row_labels)
        targets[row, :length] = torch.tensor([SLOT_TO_ID[label] for label in row_labels], dtype=torch.long)
        mask[row, :length] = True
    return targets, mask


def decode_character_logits(texts, logits, character_mask):
    """Viterbi-decode finite [batch, characters, 17] logits into exact slots.

    Masks must be contiguous prefixes matching each text's code-point length.
    All logits, including padding, must be finite and within [-1e6, 1e6].
    This bounds a 512-character float64 path sum to at most 512e6. The best
    BIO-valid path requires every entity to contain a non-whitespace character;
    no predicted span is subsequently trimmed or otherwise repaired. Ties
    select the lowest canonical label ID, then the state without non-whitespace
    content, at each predecessor and the final position.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or not texts:
        raise ValueError("Texts must be a nonempty sequence")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("Logits must be a floating-point [batch, characters, 17] tensor")
    batch, width, labels = logits.shape
    if batch != len(texts) or labels != len(SLOT_LABELS) or width > MAX_CHARACTERS:
        raise ValueError("Invalid logits dimensions")
    if not isinstance(character_mask, torch.Tensor) or character_mask.dtype != torch.bool:
        raise ValueError("Character mask must be a boolean tensor")
    if character_mask.shape != (batch, width):
        raise ValueError("Character mask dimensions do not match logits")
    if not torch.isfinite(logits).all().item():
        raise ValueError("Logits must be finite, including padding")

    scores = logits.detach().to(device="cpu", dtype=torch.float64)
    mask = character_mask.detach().to(device="cpu")
    if (scores.abs() > MAX_ABS_LOGIT).any().item():
        raise ValueError("Logits must be within the safe range [-1e6, 1e6], including padding")

    states = [(0, True)] + [
        (index, contains_nonspace)
        for index in range(1, len(SLOT_LABELS))
        for contains_nonspace in (False, True)
    ]
    state_labels = torch.tensor([index for index, _ in states])
    transitions = {}
    starts = {}
    for nonspace in (False, True):
        legal = torch.zeros((len(states), len(states)), dtype=torch.bool)
        start = torch.zeros(len(states), dtype=torch.bool)
        for current, (label_id, contains_nonspace) in enumerate(states):
            label = SLOT_LABELS[label_id]
            start[current] = label == "O" or (
                label.startswith("B-") and contains_nonspace == nonspace
            )
            for previous, (previous_id, previous_nonspace) in enumerate(states):
                previous_label = SLOT_LABELS[previous_id]
                if label == "O":
                    legal[previous, current] = previous_nonspace
                elif label.startswith("B-"):
                    legal[previous, current] = previous_nonspace and contains_nonspace == nonspace
                elif previous_label in (f"B-{label[2:]}", f"I-{label[2:]}"):
                    legal[previous, current] = contains_nonspace == (previous_nonspace or nonspace)
        transitions[nonspace] = legal
        starts[nonspace] = start
    valid_end = torch.tensor([contains_nonspace for _, contains_nonspace in states])
    results = []
    for row, text in enumerate(texts):
        map_characters(text, [], [], [])
        length = len(text)
        expected_mask = torch.arange(width) < length
        if length > width or not torch.equal(mask[row], expected_mask):
            raise ValueError("Character mask must match the text length")
        if not length:
            results.append(decode_character_bio(text, []))
            continue
        row_scores = scores[row, :length]
        best = row_scores[0, state_labels].masked_fill(~starts[not text[0].isspace()], -torch.inf)
        predecessors = []
        for position in range(1, length):
            legal = transitions[not text[position].isspace()]
            candidates = best[:, None].expand(-1, len(states)).masked_fill(~legal, -torch.inf)
            best, previous = candidates.max(dim=0)
            best = best + row_scores[position, state_labels]
            predecessors.append(previous)
        current = int(best.masked_fill(~valid_end, -torch.inf).argmax().item())
        path = [current]
        for previous in reversed(predecessors):
            current = int(previous[current].item())
            path.append(current)
        path.reverse()
        results.append(decode_character_bio(text, [SLOT_LABELS[states[index][0]] for index in path]))
    return results


class CharacterSlotModel(nn.Module):
    """Frozen encoder and trainable character BIO head.

    Future optimizers must exclude encoder parameters, including parameters
    previously managed by a different optimizer.
    """

    def __init__(self, encoder, vocabulary, label_to_id=SLOT_TO_ID):
        super().__init__()
        if not isinstance(encoder, nn.Module) or getattr(getattr(encoder, "config", None), "hidden_size", None) != HIDDEN_SIZE:
            raise ValueError("Encoder must be a module with hidden size 768")
        _validate_vocabulary(vocabulary)
        _validate_label_map(label_to_id)
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for parameter in self.encoder.parameters():
            parameter.grad = None
        self.encoder.eval()
        self.vocabulary = MappingProxyType(dict(vocabulary))
        self.character_embedding = nn.Embedding(len(vocabulary), 32, padding_idx=0)
        self.position_embedding = nn.Embedding(34, 16, padding_idx=POSITION_PADDING)
        self.uncovered_embedding = nn.Parameter(torch.zeros(HIDDEN_SIZE))
        self.head = nn.Sequential(nn.Linear(817, 128), nn.GELU(), nn.Linear(128, 17))

    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        for name, child in self.named_children():
            if name != "encoder":
                child.train(mode)
        self.encoder.eval()
        return self

    def forward(self, texts, input_ids, attention_mask, offsets, special_mask):
        """Return (logits, character mask); input tokenization is caller-supplied."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or not texts:
            raise ValueError("Texts must be a nonempty sequence")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("Input IDs must be a two-dimensional long tensor")
        batch, token_width = input_ids.shape
        if batch != len(texts) or not 1 <= token_width <= MAX_TOKENS:
            raise ValueError("Invalid token batch dimensions or 128-token limit exceeded")
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape:
            raise ValueError("Attention mask dimensions must match input IDs")
        if attention_mask.device != input_ids.device:
            raise ValueError("Token tensors must be on the same device")
        if len(offsets) != batch or len(special_mask) != batch:
            raise ValueError("There must be one offset and special-mask sequence per text")

        attention_rows = attention_mask.detach().cpu().tolist()
        mappings = []
        for text, row_offsets, row_special, row_attention in zip(texts, offsets, special_mask, attention_rows):
            if len(row_offsets) != token_width or len(row_special) != token_width:
                raise ValueError("Token metadata width must match input IDs")
            mappings.append(map_characters(text, row_offsets, row_special, row_attention))

        width = max(map(len, texts))
        device = input_ids.device
        char_ids = torch.zeros((batch, width), dtype=torch.long, device=device)
        token_indices = torch.zeros((batch, width), dtype=torch.long, device=device)
        positions = torch.full((batch, width), POSITION_PADDING, dtype=torch.long, device=device)
        mask = torch.zeros((batch, width), dtype=torch.bool, device=device)
        covered = torch.zeros((batch, width), dtype=torch.bool, device=device)
        for row, (text, mapping) in enumerate(zip(texts, mappings)):
            for position, (character, token) in enumerate(zip(text, mapping)):
                mask[row, position] = True
                char_ids[row, position] = self.vocabulary.get(character, 1)
                if token is None:
                    positions[row, position] = POSITION_UNCOVERED
                else:
                    covered[row, position] = True
                    token_indices[row, position] = token
                    positions[row, position] = min(position - offsets[row][token][0], 31)

        self.encoder.eval()
        with torch.no_grad():
            token_hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if token_hidden.shape != (batch, token_width, HIDDEN_SIZE):
            raise ValueError("Encoder output must have shape [batch, tokens, 768]")
        aligned = torch.gather(token_hidden, 1, token_indices.unsqueeze(-1).expand(-1, -1, HIDDEN_SIZE))
        aligned = torch.where(covered.unsqueeze(-1), aligned, self.uncovered_embedding)
        features = torch.cat(
            (aligned, self.character_embedding(char_ids), self.position_embedding(positions),
             covered.unsqueeze(-1).to(dtype=aligned.dtype)),
            dim=-1,
        )
        logits = self.head(features).masked_fill(~mask.unsqueeze(-1), 0)
        return logits, mask
