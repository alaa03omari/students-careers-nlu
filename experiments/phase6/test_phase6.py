"""Offline invariants. Fixtures never enter the development study."""
import unittest
from .analysis import inspect,owner_keys,keys,same_sentence,unpack
from .common import weights,partition,SEEDS,REF,ARTIFACT,read,require
from .tables import decision,describe_values


def fixture():
    row=dict(id="fixture",text="aa? bb!",dialect="unknown",orthography="mixed",
             segments=[dict(segment_id="x",start=0,end=3,intent="a"),
                       dict(segment_id="y",start=4,end=7,intent="b")],
             slots=[dict(name="major",start=0,end=2,segment_id="x"),
                    dict(name="city",start=4,end=6,segment_id="y")])
    pred=dict(id="fixture",pred=[(0,3,"a"),(4,7,"b")],given=["a","b"],dialect=[],
              bio={"segment":list(owner_keys(row))},oracle=list(owner_keys(row)),boundary_counts=[2,2,2])
    return row,pred


def score(r,p,probes=()):
    return inspect(r,p,"segment",probes)


class Study(unittest.TestCase):
    def test_presence_is_physical_and_filter_preserves_null(self):
        from .intervene import support,filter_pairs
        row,p=fixture()
        row["slots"][1]["segment_id"]=None
        allowed=support([row])
        orig=owner_keys(row)
        self.assertEqual(filter_pairs(orig|{("major",4,6,None)},p["pred"],allowed),orig)
        self.assertEqual(filter_pairs(orig,[(0,3,"b"),(4,7,"a")],allowed),set())

    def test_start_penalty_only(self):
        import numpy as np
        from .intervene import decode
        from experiments.phase3.decode import N
        logits=np.zeros((1,N))
        logits[0,1]=2.
        def run(mode):
            return decode(mode,"x",{},[(0,0),(0,1),(0,0)],[(0,1,"a")],logits,None,{"a":{"major":1}})
        self.assertEqual(run("C"),run("F"))
        self.assertTrue(run("C"))
        self.assertFalse(run("P"))
        self.assertEqual(logits[0,1],2.)
        with self.assertRaises(ValueError):
            run("PF")

    def test_dispersions(self):
        d=describe_values([1,2,3,4,5])
        self.assertAlmostEqual(d["sd"],2.5**.5)
        self.assertEqual(d["max_seeds"],[211])
        self.assertEqual(d["mean"],3)

    def test_decision_consistency(self):
        a=dict(multi=.3,single=.5,overall=.4,slot=.6,owned=.55,fp=.3,jordanian=.9,arabizi=.7)
        b=dict(a,multi=.34,slot=.63,owned=.57)
        self.assertTrue(decision([b]*5,[a]*5)["screen"])
        self.assertFalse(decision([b]*3+[a]*2,[a]*5)["screen"])
        self.assertFalse(decision([dict(b,fp=.31)]*5,[a]*5)["screen"])
        self.assertFalse(decision([dict(b,owned=.55)]*5,[a]*5)["screen"])

    def test_protected_and_unknown(self):
        for name in ("test","review","challenge","imported","../train"):
            with self.assertRaises(ValueError):
                partition(name)
        for args in [(42,"D"),(39,"A"),(73,"../A")]:
            with self.assertRaises(ValueError):
                weights(*args)

    def test_perfect(self):
        r,p=fixture()
        c,f,_,_=score(r,p)
        self.assertEqual(c["owned_hit"],2)
        self.assertEqual(f,{"complete"})
        self.assertIn("tasks2",list(keys(r)))

    def test_wrong_intent_order(self):
        r,p=fixture()
        p.update(pred=[(0,3,"b"),(4,7,"a")],given=["b","a"])
        c,f,_,_=score(r,p)
        self.assertTrue({"swap","displaced_intent","incorrect_intent","intent_only"}<=f)
        self.assertEqual((c["boundary_exact"],c["task_set"],c["joint_hit"],c["complete"]),(1,1,0,0))

    def test_duplicate_and_missing(self):
        r,p=fixture()
        p.update(pred=[(0,3,"a"),(4,7,"a")],given=["a","a"])
        c,f,_,_=score(r,p)
        self.assertTrue({"missing_intent","duplicate_intent"}<=f)
        self.assertNotIn("displaced_intent",f)
        self.assertEqual(c["count_exact"],1)

    def test_wrong_and_nullable_link(self):
        r,p=fixture()
        r["slots"][1]["segment_id"]=None
        p["bio"]["segment"]=[("major",0,2,(4,7)),("city",4,6,None)]
        c,f,_,_=score(r,p)
        self.assertTrue({"wrong_owner","nullable_reference","cross_segment"}<=f)
        self.assertEqual((c["slot_hit"],c["owned_hit"],c["complete"]),(2,1,0))
        self.assertTrue(unpack([["city",4,6,None]])!=unpack([["city",4,6,"unresolved"]]))

    def test_same_span_wrong_type(self):
        r,p=fixture()
        p["bio"]["segment"]=[("city",0,2,(0,3)),("city",4,6,(4,7))]
        c,f,_,_=score(r,p)
        self.assertIn("wrong_type",f)
        self.assertEqual((c["slot_hit"],c["span_hit"]),(1,2))
        self.assertNotIn("span",f)

    def test_missing_shift_and_extra(self):
        r,p=fixture()
        p["bio"]["segment"]=[("major",0,1,(0,3)),("city",2,3,(0,3))]
        c,f,_,_=score(r,p)
        self.assertTrue({"span","missing_entity","hallucination","entity_only"}<=f)
        self.assertEqual((c["missing"],c["extra"]),(2,2))

    def test_split_count_and_sentence(self):
        r,p=fixture()
        p["pred"]=[(0,7,"a")]
        c,f,_,_=score(r,p)
        self.assertIn("boundary",f)
        self.assertEqual((c["deficit"],c["count_exact"],c["intent_hits"]),(1,0,2))
        self.assertFalse(same_sentence(r))
        r["text"]="aa, bb!"
        self.assertTrue(same_sentence(r))

    def test_context(self):
        r,p=fixture()
        probe=dict(index=0,isolated_intent="a",full_spans=[],isolated_spans=[["major",0,2]],same_tokens=True)
        _,f,_,d=score(r,p,[probe])
        self.assertIn("context_loss",f)
        self.assertEqual((d["joint_loss"],d["intent_loss"],d["slots_loss"]),(1,0,1))

    def test_reference(self):
        self.assertEqual(len(SEEDS),5)
        for a in "ABC":
            self.assertTrue((weights(42,a)/ARTIFACT).exists())
        self.assertEqual(read(REF/"design.json")["validation"]["messages"],302)
