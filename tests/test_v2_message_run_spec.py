import hashlib
import json
import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, replace
from itertools import permutations

from pydantic import ValidationError

from src.data.generation.v2_messages.run_spec import RunSpecification


# Pin the wire contract independently of the implementation's version and helpers.
DOMAIN = "scnlu-v2-run-spec-v1"
INPUTS = dict(
    run_id="run-1",
    plan_sha256="a" * 64,
    scenario_catalog_sha256="b" * 64,
    descriptor_set_sha256="c" * 64,
    realization_policy_sha256="d" * 64,
    selection_policy_sha256="e" * 64,
    retry_policy_sha256="f" * 64,
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def wire(payload):
    return canonical({"domain": DOMAIN, "payload": payload})


class RunSpecificationTests(unittest.TestCase):
    def setUp(self):
        self.spec = RunSpecification(**INPUTS)
        self.encoded = wire(INPUTS)

    def assert_invalid_payload(self, payload):
        with self.assertRaises(ValidationError):
            RunSpecification(**payload)
        with self.assertRaises(ValueError):
            RunSpecification.from_json(wire(payload))

    def test_frozen_scalar_fields_and_detached_exports(self):
        source = INPUTS.copy()
        spec = RunSpecification(**source)
        original_digest = spec.run_spec_sha256
        for name in INPUTS:
            with self.subTest(name=name):
                self.assertIs(type(getattr(spec, name)), str)
                with self.assertRaises(FrozenInstanceError):
                    setattr(spec, name, "0" * 64)
                with self.assertRaises(FrozenInstanceError):
                    delattr(spec, name)
        source.clear()
        exported = spec._body()
        exported["payload"].clear()
        exported["domain"] = "other"
        self.assertEqual(spec.to_json(), self.encoded)
        self.assertEqual(spec.run_spec_sha256, original_digest)

    def test_alias_cannot_reinitialize_or_restore_state(self):
        alias = self.spec
        other = replace(self.spec, run_id="run-2")
        with self.assertRaises(FrozenInstanceError):
            alias.__init__(**dict(INPUTS, run_id="run-2"))
        with self.assertRaises(FrozenInstanceError):
            alias.__setstate__(other.__getstate__())
        self.assertEqual(self.spec.to_json(), self.encoded)

    def test_all_fields_required_without_type_coercion(self):
        for key in INPUTS:
            missing = INPUTS.copy()
            del missing[key]
            with self.subTest(missing=key):
                self.assert_invalid_payload(missing)
            for value in (None, True, False, 0, -1, 10**100, 1.5, [], {}, ["run-1"]):
                with self.subTest(key=key, value=value):
                    self.assert_invalid_payload({**INPUTS, key: value})
            with self.subTest(key=key), self.assertRaises(ValidationError):
                replace(self.spec, **{key: INPUTS[key].encode()})

    def test_identifiers_and_hex_digests_are_strict(self):
        for value in ("", " ", "run 1", "run\n", "a\u00a0b", "\ud800", "\udfff"):
            with self.subTest(run_id=value):
                self.assert_invalid_payload(dict(INPUTS, run_id=value))
        for key in INPUTS.keys() - {"run_id"}:
            for value in ("a" * 63, "0" * 65, "A" * 64, "g" * 64, "1" * 64 + "\n", "１" * 64):
                with self.subTest(key=key, value=value):
                    self.assert_invalid_payload({**INPUTS, key: value})

    def test_nonfinite_numbers_and_overflow_are_rejected(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e9999", "-0.0"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                RunSpecification.from_json(self.encoded.replace('"run-1"', token))

    def test_unknown_fields_approval_metadata_and_embedded_digest_rejected(self):
        for key, value in (
            ("extra", None), ("approved", True), ("approval_id", "a1"),
            ("approved_by", "operator"), ("approved_at", "2026-01-01T00:00:00Z"),
            ("expires_at", "2027-01-01T00:00:00Z"), ("approval_reference", "local"),
            ("approval", {"approved": True}), ("run_spec_sha256", self.spec.run_spec_sha256),
        ):
            with self.subTest(key=key):
                self.assert_invalid_payload({**INPUTS, key: value})
                envelope = {"domain": DOMAIN, "payload": INPUTS, key: value}
                with self.assertRaises(ValueError):
                    RunSpecification.from_json(canonical(envelope))

    def test_duplicate_keys_including_equivalent_escapes(self):
        for key in ("domain", "payload", *INPUTS):
            marker = f'"{key}":'
            duplicate = self.encoded.replace(marker, marker + "null," + marker, 1)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate"):
                RunSpecification.from_json(duplicate)
        duplicate = self.encoded.replace('"run_id":', r'"run\u005fid":"run-1","run_id":')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            RunSpecification.from_json(duplicate)

    def test_invalid_envelopes_versions_and_noncanonical_json(self):
        for encoded in (
            None, self.encoded.encode(), "{", "null", "[]", "{}", canonical(INPUTS),
            canonical({"payload": INPUTS}), canonical({"domain": DOMAIN}), wire([]),
            self.encoded.replace(DOMAIN, "scnlu-v2-run-spec-v2"),
            self.encoded + "\n", "\ufeff" + self.encoded,
            '{"payload":' + canonical(INPUTS) + ',"domain":"' + DOMAIN + '"}',
        ):
            with self.subTest(encoded=encoded), self.assertRaises(ValueError):
                RunSpecification.from_json(encoded)

    def test_constructor_field_order_does_not_change_wire_bytes(self):
        for order in permutations(INPUTS):
            spec = RunSpecification(**{key: INPUTS[key] for key in order})
            self.assertEqual(spec.to_json(), self.encoded, order)

    def test_identity_covers_version_and_every_input(self):
        expected = hashlib.sha256(self.encoded.encode("utf-8")).hexdigest()
        self.assertEqual(self.spec.run_spec_sha256, expected)
        self.assertNotEqual(expected, hashlib.sha256(canonical(INPUTS).encode("utf-8")).hexdigest())
        for key in INPUTS:
            with self.subTest(key=key):
                changed = replace(self.spec, **{key: "0" * 64})
                self.assertNotEqual(changed.run_spec_sha256, expected)

    def test_non_test_smoke_scope_is_explicit_and_digest_bound(self):
        for split in ("train", "validation"):
            scoped = replace(self.spec, target_split=split)
            self.assertNotEqual(scoped.run_spec_sha256, self.spec.run_spec_sha256)
            self.assertEqual(RunSpecification.from_json(scoped.to_json()).target_split, split)
            self.assertEqual(json.loads(scoped.to_json())["domain"], "scnlu-v2-run-spec-v2")
        with self.assertRaises(ValidationError):
            replace(self.spec, target_split="test")
        self.assertNotIn("target_split", json.loads(self.encoded)["payload"])

    def test_unicode_round_trip_preserves_exact_code_points(self):
        identifiers = ("تشغيل-١", "run-🎓", "caf\u00e9", "cafe\u0301", 'a"b\\c')
        digests = set()
        for run_id in identifiers:
            with self.subTest(run_id=run_id):
                encoded = wire(dict(INPUTS, run_id=run_id))
                spec = RunSpecification.from_json(encoded)
                self.assertEqual(spec.run_id, run_id)
                self.assertEqual(spec.to_json(), encoded)
                self.assertEqual(spec.run_spec_sha256, hashlib.sha256(encoded.encode("utf-8")).hexdigest())
                digests.add(spec.run_spec_sha256)
        self.assertEqual(len(digests), len(identifiers))

    def test_json_copy_and_pickle_reconstruct_frozen_values(self):
        restored = [RunSpecification.from_json(self.encoded), copy(self.spec), deepcopy(self.spec)]
        restored.extend(
            pickle.loads(pickle.dumps(self.spec, protocol=protocol))
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
        )
        for index, spec in enumerate(restored):
            with self.subTest(index=index):
                self.assertIs(type(spec), RunSpecification)
                self.assertIsNot(spec, self.spec)
                self.assertEqual(spec, self.spec)
                self.assertEqual(spec.to_json(), self.encoded)
                self.assertEqual(spec.run_spec_sha256, self.spec.run_spec_sha256)
                with self.assertRaises(FrozenInstanceError):
                    spec.run_id = "run-2"
