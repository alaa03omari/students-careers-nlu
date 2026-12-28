"""Offline Phase 5 invariants. Experimental / Weakly Supervised / Not Approved."""
import copy
import random
import unittest
from .data import ARMS, MARK, bank, directory, partition, rewrite, project, signatures, audit
from .decompose import classify_errors, summary
from .effects import contrasts, compute
from .overlap import check_structure


class Controlled(unittest.TestCase):
    def test_closed_partitions(self):
        for name in ["../train","review","challenge","import","test"]:
            with self.assertRaises(ValueError):
                partition(name)
            with self.assertRaises(ValueError):
                directory(name)

    def test_offsets_and_null(self):
        r = dict(text="x A. عمان",dialect="unknown",language="mixed",orthography="mixed",
                 segments=[dict(start=a,end=b,segment_id=i,intent="i",dialogue_act="q")
                           for a,b,i in [(0,4,"a"),(5,9,"b")]],
                 slots=[dict(start=2,end=3,value="A",slot_id="x",name="major",segment_id=None),
                        dict(start=5,end=9,value="عمان",slot_id="y",name="city",segment_id="b")])
        orig = copy.deepcopy(r)
        out = rewrite(r,bank(),random.Random(505))
        check_structure(r,out)
        self.assertEqual(r,orig)
        self.assertEqual(out["designation"],MARK)
        self.assertNotEqual(out["text"],r["text"])
        out["slots"][0]["segment_id"]="a"
        with self.assertRaises(ValueError):
            check_structure(r,out)

    def test_real_projection(self):
        rows = project()
        self.assertEqual(signatures(rows),signatures(project()))
        val = partition("validation")
        self.assertEqual((len(rows),len(val)),(1944,302))
        checks = audit(rows,val)
        self.assertEqual(len({c["sha256"] for c in checks.values()}),6)
        with self.assertRaises(ValueError):
            audit(rows,[next(r for r in rows if r['slots'])])

    def test_factorial(self):
        self.assertEqual(list(ARMS.values()),[(False,False),(True,False),(False,True),(True,True)])
        v = contrasts(10,13,14,19)
        self.assertEqual((v["augmentation_main"],v["presence_main"],v["interaction"]),(4,5,2))
        with self.assertRaises(ValueError):
            compute({"A":[]})

    def test_concurrent_and_single_errors(self):
        row = dict(id="x",text="hi",dialect="unknown",orthography="mixed",
                   segments=[dict(segment_id="s",intent="i")],slots=[])
        seg = {("segment",1,2)}
        truth = {("city",0,2,(0,2))}
        item = dict(owners=truth,oracle=truth,decoded={"segment":{("city",0,2,None)}},
                    segments=(seg,seg),intent=[(0,0)],intent_joint=(seg,seg))
        def classify():
            return classify_errors(row,item,[(0,0),(0,2)],["i","j"])
        first = classify()
        self.assertEqual(first["errors"],["owner"])
        self.assertEqual((first["counts"]["exact"],first["counts"]["linked"]),(1,0))
        item.update(intent=[(0,1)],intent_joint=(seg,set()),decoded={"segment":{("major",0,2,None)}})
        second = classify()
        self.assertEqual(second["errors"],["intent","missing","extra"])
        self.assertEqual(second["extra_kind"],["wrong_type"])
        v = summary([first,second])["all"]
        self.assertEqual(v["attribution"]["multiple_components"],1)
        self.assertEqual(v["first_failure"],{"ownership":1,"intent":1})
