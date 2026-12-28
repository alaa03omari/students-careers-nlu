import unittest
import numpy as np

from .common import partition,MARK
from .augment import dialect_rows
from .decoding import word_path,segmented,raw_spans,N
from .scoring import details,summary
from .context import replace
import random


class Phase4Tests(unittest.TestCase):
    def test_development_only(self):
        for name in ("test","challenge","review","../train"):
            with self.assertRaises(ValueError):
                partition(name)

    def test_unique_augmentation(self):
        self.assertEqual(len(dialect_rows([])),48)

    def test_replacement_preserves_nullable_links(self):
        r = dict(text="a b. c",segments=[dict(start=0,end=4),dict(start=5,end=6)],
                 slots=[dict(name="major",start=2,end=3,value="b",segment_id=None),
                        dict(name="city",start=5,end=6,value="c",segment_id="s2")])
        out = replace(r,random.Random(4))
        self.assertEqual(r["text"],"a b. c")
        self.assertEqual(out["designation"],MARK)
        self.assertEqual([s["segment_id"] for s in out["slots"]],[None,"s2"])
        self.assertNotEqual(out["text"],r["text"])
        for s in out["slots"]:
            self.assertEqual(out["text"][s["start"]:s["end"]],s["value"])

    def test_latin_word_integrity(self):
        a = np.zeros((4,N))
        a[2,1] = 10
        tags = word_path(a,"ab12")
        self.assertNotIn(1,tags[1:])
        a[:,2] = 10
        a[0,1] = 20
        self.assertEqual(raw_spans(word_path(a,"ab12")),({("major",0,4)},0))

    def test_nullable_vs_unresolved(self):
        truth = {("major",0,3,None)}
        it = dict(owners=truth,decoded={"x":{("major",0,3,"unresolved")}},
                  slots=({("major",0,3)},set()),intent_joint=(set(),set()),act_joint=(set(),set()),dialect=[])
        c = summary(details(it,"x",set()))
        self.assertEqual(c["slot"]["f1"],1.)
        self.assertEqual(c["owned"]["f1"],0.)
        self.assertEqual(c["complete"],0.)

    def test_segment_reset(self):
        e = np.zeros((5,N))
        e[:,2] = 8
        e[0,1] = e[3,1] = 9
        spans = segmented(e,"ab cd",[(0,2,1,2),(3,5,2,3)])
        self.assertEqual(spans,{("major",0,2),("major",3,5)})

    def test_slot_free(self):
        it = dict(owners=set(),decoded={"x":{("city",0,3,None)}},slots=(set(),set()),
                  intent_joint=(set(),set()),act_joint=(set(),set()),dialect=[])
        c = summary(details(it,"x",set()))
        self.assertEqual(c["counts"]["spurious_on_empty"],1)
        self.assertEqual(c["fp_share"],1.)
