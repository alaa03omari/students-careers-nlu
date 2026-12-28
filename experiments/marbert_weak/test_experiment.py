"""Offline tests, no access to the protected partition or review storage."""
import unittest

from .candidates import BIO, SOURCES, check_internal, decode, load, sha, vocabulary
from .metrics import classify, spans


class Isolation(unittest.TestCase):
    def setUp(self):
        self.row = dict(status="generated_candidate", group="group",
                        provenance=dict(source="internal", method="authored composition", family="group"),
                        record=dict(text="abc", id="sc-"+sha(b"abc")[:20], split="train"))

    def test_protected_partition(self):
        self.assertEqual(set(SOURCES), {"train", "validation"})
        self.row["record"]["split"] = "test"
        for partition in ("test","train","validation"):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                check_internal(self.row, partition, {"group"})

    def test_foreign_provenance(self):
        for field, value in (("source","external"),("family","wrong"),("method","other"),("partition","train")):
            row = {**self.row, "provenance": {**self.row["provenance"],field:value}}
            with self.assertRaisesRegex(ValueError,"Unverified"):
                check_internal(row, "train", {"group"})

    def test_candidate_status(self):
        for status in ("imported_candidate", "approved", "", "pending_review"):
            with self.assertRaisesRegex(ValueError,"Unverified"):
                check_internal({**self.row, "status":status}, "train", {"group"})

    def test_disallow_unlisted_family(self):
        with self.assertRaisesRegex(ValueError,"Unverified"):
            check_internal(self.row, "train", {"other"})

    def test_snapshot(self):
        data, stats = load()
        self.assertEqual([(stats[s]["messages"],stats[s]["excluded_imports"],stats[s]["dialect_eligible"])
                          for s in ("train","validation")], [(1404,7,597), (302,0,78)])
        for rows in data.values():
            for r in rows:
                self.assertEqual(set(r), {"id","text","segments","slots","dialect","language","orthography"})
        labels = vocabulary(data["train"])
        self.assertEqual((len(labels["intent"]),len(labels["bio"])),(13,17))
        self.assertFalse(set(labels["dialect"]) & {"unknown","not_applicable"})


class Agreement(unittest.TestCase):
    def test_character_boundaries(self):
        tags = ["O","B-city","I-city","B-city","O","I-city","I-major"]
        self.assertEqual(decode([BIO.index(s) for s in tags]),
                         {("city",1,3),("city",3,4),("city",5,6),("major",6,7)})

    def test_exact_span(self):
        result = spans([({("city",1,3)}, {("city",0,3)}), (set(),set())], ["city"])
        self.assertEqual(result["micro"]["f1"],0)
        self.assertEqual(result["exact_messages"],1)

    def test_macro_denominator(self):
        result = classify([(0,0),(0,1),(1,2)],["a","b","c"])
        self.assertAlmostEqual(result["macro_supported"]["f1"],1/3)
        self.assertAlmostEqual(result["micro"]["f1"],1/3)
        self.assertEqual(result["confusion_reference_rows"],[[1,1,0],[0,0,1],[0,0,0]])
        self.assertIsNone(classify([],["a"])["accuracy"])
