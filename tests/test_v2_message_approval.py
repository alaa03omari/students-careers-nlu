import hashlib
import json
import os
import pickle
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from src.data.generation.v2_messages import approval
from src.data.generation.v2_messages.approval import (
    ActiveRun, ApprovalAuthority, ApprovalError, ApprovalState, ApprovedRunReference,
)
from src.data.generation.v2_messages.run_spec import RunSpecification


NOW = 1_800_000_000_000_000
DEADLINE = NOW + 60_000_000


def reviewed_spec():
    return RunSpecification(
        run_id="run-تجربة", plan_sha256="1" * 64, scenario_catalog_sha256="2" * 64,
        descriptor_set_sha256="3" * 64, realization_policy_sha256="4" * 64,
        selection_policy_sha256="5" * 64, retry_policy_sha256="6" * 64,
    )


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "development" / "approvals.sqlite3"
        self.clock = self.enterContext(patch.object(approval, "_now", return_value=NOW))
        self.enterContext(patch.object(approval.getpass, "getuser", return_value="local operator"))
        self.authority = ApprovalAuthority.create(self.path)
        self.spec = reviewed_spec()
        self.ref = self.authority.approve(self.spec, expires_at=DEADLINE)

    def test_default_registry_uses_local_state_and_never_auto_creates(self):
        root = self.path.parent / "local-state"
        with patch.dict(os.environ, LOCALAPPDATA=str(root), XDG_STATE_HOME=str(root)):
            path = approval.default_registry_path()
            self.assertTrue(path.is_relative_to(root))
            with self.assertRaises(ApprovalError):
                ApprovalAuthority()
            self.assertFalse(root.exists())
            other = ApprovalAuthority.create()
            self.assertTrue(path.is_file())
            with self.assertRaises(ApprovalError):
                other.activate(self.ref, self.spec)

    def test_explicit_review_persists_exact_spec_and_timestamps(self):
        self.assertRegex(self.ref.approval_id, r"^[a-f0-9]{32}$")
        self.assertEqual(self.ref.approved_by, "local operator")
        self.assertEqual((self.ref.approved_at, self.ref.expires_at), (NOW, DEADLINE))
        self.assertEqual(self.ref.run_id, self.spec.run_id)
        self.assertEqual(self.ref.run_spec_sha256, self.spec.run_spec_sha256)
        self.assertEqual(self.ref.scenario_catalog_sha256, self.spec.scenario_catalog_sha256)
        reopened = ApprovalAuthority(self.path)
        self.assertEqual(reopened.lookup(self.spec.run_id), (self.ref, ApprovalState.APPROVED))
        self.clock.return_value = NOW + 1
        handle = reopened.activate(self.ref, self.spec)
        self.assertEqual(self.authority.lookup(self.spec.run_id)[1], ApprovalState.ACTIVE)
        detached = reopened.verify_active(handle)
        self.assertEqual(detached, self.spec)
        self.assertIsNot(detached, self.spec)
        object.__setattr__(detached, "run_id", "changed")
        self.assertEqual(reopened.verify_active(handle), self.spec)
        self.clock.return_value = NOW + 2
        reopened.complete(handle)
        self.assertEqual(self.authority.lookup(self.spec.run_id)[1], ApprovalState.COMPLETED)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT spec_json, activated_at, changed_at FROM approvals").fetchone(),
                (self.spec.to_json(), NOW + 1, NOW + 2),
            )

    def test_frozen_strict_receipt(self):
        for key in asdict(self.ref):
            with self.subTest(key=key), self.assertRaises(FrozenInstanceError):
                setattr(self.ref, key, "other")
        with self.assertRaises(FrozenInstanceError):
            self.ref.__init__(**asdict(self.ref))
        with self.assertRaises(FrozenInstanceError):
            self.ref.__setstate__([])
        for key, value in (
            ("extra", "value"), ("approval_id", "x"), ("run_id", "bad id"),
            ("run_spec_sha256", "A" * 64), ("scenario_catalog_sha256", "b" * 63),
            ("approved_by", " "), ("approved_at", -1), ("approved_at", True),
            ("expires_at", str(DEADLINE)), ("expires_at", float(DEADLINE)),
            ("expires_at", NOW), ("expires_at", 2**63),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                ApprovedRunReference(**{**asdict(self.ref), key: value})
        encoded = self.ref.to_json()
        for invalid in (
            encoded + "\n", encoded.encode(), "[]", "{", "{}",
            encoded.replace('"run_id":', '"run_id":"other","run_id":'),
            encoded.replace('"run_id":', '"state":"ACTIVE","run_id":'),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ApprovalError):
                ApprovedRunReference.from_json(invalid)

    def test_missing_and_substituted_references_cannot_consume_approval(self):
        for key, value in (
            ("run_id", "missing"), ("approval_id", "0" * 32),
            ("run_spec_sha256", "a" * 64), ("scenario_catalog_sha256", "b" * 64),
            ("approved_by", "someone else"), ("approved_at", NOW - 1),
            ("expires_at", DEADLINE + 1),
        ):
            other = replace(self.ref, **{key: value})
            with self.subTest(key=key):
                with self.assertRaises(ApprovalError):
                    self.authority.activate(other, self.spec)
                with self.assertRaises(ApprovalError):
                    self.authority.revoke(other)
        for invalid in (None, self.ref.to_json(), asdict(self.ref)):
            with self.assertRaises(ApprovalError):
                self.authority.activate(invalid, self.spec)
        self.assertEqual(self.authority.lookup(self.spec.run_id), (self.ref, ApprovalState.APPROVED))

    def test_spec_substitution_even_with_recomputed_receipt(self):
        for key in asdict(self.spec):
            value = "train" if key == "target_split" else "f" * 64
            other = replace(self.spec, **{key: value})
            changed = replace(
                self.ref, run_id=other.run_id, run_spec_sha256=other.run_spec_sha256,
                scenario_catalog_sha256=other.scenario_catalog_sha256,
            )
            for ref in (self.ref, changed):
                with self.subTest(key=key, ref=ref), self.assertRaises(ApprovalError):
                    self.authority.activate(ref, other)
        self.authority.activate(self.ref, self.spec)

    def test_duplicate_ids_and_reapproval_after_completion(self):
        other = replace(self.spec, run_id="another")
        with patch.object(approval, "uuid4") as generate:
            generate.return_value.hex = self.ref.approval_id
            with self.assertRaises(ApprovalError):
                self.authority.approve(other, expires_at=DEADLINE)
        with self.assertRaises(ApprovalError):
            self.authority.lookup(other.run_id)
        other_ref = self.authority.approve(other, expires_at=DEADLINE)
        self.assertNotEqual(other_ref.approval_id, self.ref.approval_id)
        for spec in (self.spec, replace(self.spec, plan_sha256="0" * 64)):
            with self.assertRaises(ApprovalError):
                self.authority.approve(spec, expires_at=DEADLINE)
        handle = self.authority.activate(self.ref, self.spec)
        self.authority.complete(handle)
        with self.assertRaises(ApprovalError):
            ApprovalAuthority(self.path).approve(self.spec, expires_at=DEADLINE)

    def test_activation_has_one_winner_across_connections(self):
        barrier = Barrier(2)

        def activate(authority):
            barrier.wait(timeout=10)
            try:
                return authority.activate(self.ref, self.spec)
            except ApprovalError as error:
                return str(error)

        authorities = (self.authority, ApprovalAuthority(self.path))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(activate, authorities))
        self.assertEqual(sum(isinstance(result, ActiveRun) for result in results), 1)
        self.assertIn("Run is ACTIVE", results)
        self.assertEqual(self.authority.lookup(self.spec.run_id)[1], ApprovalState.ACTIVE)

    def test_transaction_rolls_back_after_update(self):
        transition = ApprovalAuthority._transition

        def interrupted(*args):
            transition(*args)
            raise RuntimeError("interrupted")

        with patch.object(ApprovalAuthority, "_transition", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.authority.activate(self.ref, self.spec)
        reopened = ApprovalAuthority(self.path)
        self.assertEqual(reopened.lookup(self.spec.run_id), (self.ref, ApprovalState.APPROVED))
        reopened.activate(self.ref, self.spec)

    def test_expiry_before_activation_is_persisted_even_on_denial(self):
        for deadline in (NOW, NOW - 1, True, 2**63):
            with self.subTest(deadline=deadline), self.assertRaises(ApprovalError):
                self.authority.approve(replace(self.spec, run_id="other"), expires_at=deadline)
        with self.assertRaises(ApprovalError):
            self.authority.lookup("other")
        self.clock.return_value = DEADLINE
        with self.assertRaisesRegex(ApprovalError, "EXPIRED"):
            self.authority.activate(self.ref, self.spec)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT state FROM approvals").fetchone(), ("EXPIRED",))
        self.clock.return_value = NOW
        with self.assertRaises(ApprovalError):
            self.authority.activate(self.ref, self.spec)

    def test_active_run_checked_at_expiry_boundary(self):
        handle = self.authority.activate(self.ref, self.spec)
        self.clock.return_value = DEADLINE - 1
        self.assertEqual(self.authority.verify_active(handle), self.spec)
        self.clock.return_value = DEADLINE
        with self.assertRaisesRegex(ApprovalError, "EXPIRED"):
            self.authority.verify_active(handle)
        self.assert_terminal(ApprovalState.EXPIRED, handle)

    def assert_terminal(self, state, handle):
        reopened = ApprovalAuthority(self.path)
        self.assertEqual(reopened.lookup(self.spec.run_id), (self.ref, state))
        for operation, args in (
            (self.authority.complete, (handle,)), (self.authority.verify_active, (handle,)),
            (reopened.activate, (self.ref, self.spec)), (reopened.revoke, (self.ref,)),
            (reopened.fail, (self.ref,)),
        ):
            with self.subTest(state=state, operation=operation.__name__), self.assertRaises(ApprovalError):
                operation(*args)
        self.assertEqual(reopened.lookup(self.spec.run_id), (self.ref, state))

    def test_no_completion_before_activation_or_after_completion(self):
        for invalid in (self.ref, ActiveRun(), None):
            with self.assertRaises(ApprovalError):
                self.authority.complete(invalid)
        handle = self.authority.activate(self.ref, self.spec)
        self.authority.complete(handle)
        self.assert_terminal(ApprovalState.COMPLETED, handle)

    def test_revocation_before_and_after_activation(self):
        other = replace(self.spec, run_id="other")
        receipt = self.authority.approve(other, expires_at=DEADLINE)
        self.authority.revoke(receipt)
        with self.assertRaisesRegex(ApprovalError, "REVOKED"):
            self.authority.activate(receipt, other)
        handle = self.authority.activate(self.ref, self.spec)
        ApprovalAuthority(self.path).revoke(self.ref)
        self.assert_terminal(ApprovalState.REVOKED, handle)

    def test_restart_cannot_reactivate_or_adopt_interrupted_run(self):
        handle = self.authority.activate(self.ref, self.spec)
        reopened = ApprovalAuthority(self.path)
        with self.assertRaises(ApprovalError):
            reopened.activate(self.ref, self.spec)
        with self.assertRaises(ApprovalError):
            reopened.verify_active(handle)
        reopened.fail(self.ref)
        self.assert_terminal(ApprovalState.FAILED, handle)

    def test_failed_preparation_consumes_the_run_id(self):
        self.authority.fail(self.ref)
        self.assert_terminal(ApprovalState.FAILED, ActiveRun())
        with self.assertRaises(ApprovalError):
            self.authority.approve(self.spec, expires_at=DEADLINE)

    def test_live_handle_requires_original_activation_even_with_matching_receipt(self):
        # Same receipt and frozen timestamp, but independent activations.
        second_path = self.path.with_name("second.sqlite3")
        with closing(sqlite3.connect(self.path)) as db, closing(sqlite3.connect(second_path)) as other:
            db.backup(other)
        handle = self.authority.activate(self.ref, self.spec)
        other_authority = ApprovalAuthority(second_path)
        other_authority.activate(self.ref, self.spec)
        second_path.replace(self.path)
        self.assertEqual(self.authority.lookup(self.spec.run_id), (self.ref, ApprovalState.ACTIVE))
        with self.assertRaisesRegex(ApprovalError, "Activation mismatch"):
            self.authority.verify_active(handle)
        with self.assertRaisesRegex(ApprovalError, "Activation mismatch"):
            self.authority.complete(handle)

    def test_only_data_round_trips_and_never_confers_live_authority(self):
        handle = self.authority.activate(self.ref, self.spec)
        for live in (self.authority, handle):
            for operation in (copy, deepcopy, pickle.dumps, json.dumps):
                with self.subTest(operation=operation, live=live), self.assertRaises(TypeError):
                    operation(live)
        for receipt in (
            copy(self.ref), deepcopy(self.ref), pickle.loads(pickle.dumps(self.ref)),
            ApprovedRunReference.from_json(self.ref.to_json()),
        ):
            self.assertEqual(receipt, self.ref)
            with self.assertRaises(ApprovalError):
                self.authority.verify_active(receipt)
            with self.assertRaises(ApprovalError):
                self.authority.activate(receipt, self.spec)
        self.assertEqual(self.authority.verify_active(handle), self.spec)

    def test_missing_replaced_and_malformed_registry_fail_closed(self):
        with self.assertRaises(ApprovalError):
            ApprovalAuthority.create(self.path)
        handle = self.authority.activate(self.ref, self.spec)
        self.path.unlink()
        with self.assertRaises(ApprovalError):
            self.authority.verify_active(handle)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"not a database")
        with self.assertRaises(ApprovalError):
            ApprovalAuthority(self.path)
        self.path.unlink()
        other = ApprovalAuthority.create(self.path)
        receipt = other.approve(self.spec, expires_at=DEADLINE)
        other.activate(receipt, self.spec)
        with self.assertRaises(ApprovalError):
            self.authority.verify_active(handle)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("ALTER TABLE approvals ADD COLUMN unexpected TEXT")
        with self.assertRaisesRegex(ApprovalError, "schema"):
            other.lookup(self.spec.run_id)

    def test_row_tampering_and_inconsistent_rehashed_storage(self):
        handle = self.authority.activate(self.ref, self.spec)
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            original = dict(db.execute("SELECT * FROM approvals").fetchone())
            del original["record_sha256"]
            for changes in (
                {"reference_json": "{}"}, {"spec_json": "{"},
                {"spec_json": replace(self.spec, scenario_catalog_sha256="f" * 64).to_json()},
                {"approval_id": "0" * 32}, {"changed_at": NOW - 1},
                {"activated_at": None}, {"state": "APPROVED"},
            ):
                values = {**original, **changes}
                body = {"domain": "scnlu-v2-approval-record-v1", "payload": values}
                encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                for checksum in ("0" * 64, hashlib.sha256(encoded.encode("utf-8")).hexdigest()):
                    with db:
                        db.execute(
                            "UPDATE approvals SET reference_json=:reference_json, spec_json=:spec_json, "
                            "approval_id=:approval_id, changed_at=:changed_at, activated_at=:activated_at, "
                            "state=:state, record_sha256=:checksum",
                            {**values, "checksum": checksum},
                        )
                    with self.subTest(changes=changes, checksum=checksum), self.assertRaises(ApprovalError):
                        self.authority.verify_active(handle)
                    with self.assertRaises(ApprovalError):
                        self.authority.lookup(self.spec.run_id)
