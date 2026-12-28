"""Artificial fixtures in temporary directories. No actual human events."""
from tempfile import TemporaryDirectory
import unittest
import copy
from .workflow import *
from .audit import reconstruct


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()/"fixture"
        initialize(self.root)
        self.pool="development"
        self.text="شو؟ A🌱!"
        self.meta=dict(origin="new_internal_human",source="fixture1",speaker="fixture2",family="fixture3",
                       consent=True,privacy_checked=True,fresh=True,independent=True)
        self.ident=register(self.pool,self.text,self.meta,"fixture0",self.root)
        self.data=dict(language="mixed",dialect="unknown",orthography="mixed",script_style="mixed_arabic_latin",
            emotion=["confusion","anxiety"],comparisons=[],
            segments=[dict(segment_id="s1",start=0,end=3,text="شو؟",intent="no_task",dialogue_act="question"),
                      dict(segment_id="s2",start=4,end=7,text="A🌱!",intent="ask_salary",dialogue_act="question")],
            slots=[dict(slot_id="e1",start=4,end=6,name="major",value="A🌱",ownership="ambiguous",segment_id=None)])

    def form(self,step,actor):
        return packet(self.pool,self.ident,step,actor,self.root)

    def send(self,step,actor,data=None):
        f=self.form(step,actor)
        f["reason"]="test-only decision"
        if step not in ("reject","approve","return"):
            f["annotation"]=data or self.data
        return submit(self.pool,f,actor,self.root)

    def test_independent_required(self):
        self.assertEqual(self.send("first","fixture4"),"reviewed")
        for step,who in [("second","fixture4"),("adjudicate","fixture6"),("approve","fixture7")]:
            with self.assertRaises(ValueError):
                self.form(step,who)
        f=self.form("second","fixture5")
        self.assertNotIn("reviews",f)
        self.assertEqual(f["annotation"],blank())
        with connection(self.pool,self.root) as db:
            self.assertEqual(summary(db)["single_review"],1)
            self.assertIsNone(summary(db)["disagreement_rate"])

    def test_review_flow(self):
        self.send("first","fixture4")
        self.send("second","fixture5",dict(self.data,dialect="jordanian"))
        with self.assertRaises(ValueError):
            self.form("adjudicate","fixture5")
        self.assertEqual(self.form("adjudicate","fixture6")["disagreements"],["dialect"])
        self.send("adjudicate","fixture6")
        with self.assertRaises(ValueError):
            self.form("approve","fixture6")
        f=self.form("approve","fixture7")
        f.update(reason="fixture",annotation=dict(self.data,emotion=["unknown"]))
        with self.assertRaises(ValueError):
            submit(self.pool,f,"fixture7",self.root)
        self.assertEqual(self.send("approve","fixture7"),"approved")
        with self.assertRaises(ValueError):
            self.send("first","fixture8")
        with connection(self.pool,self.root) as db:
            self.assertEqual(summary(db)["disagreements"],1)

    def test_tamper_and_stale(self):
        f=self.form("first","fixture4")
        f.update(text=self.text.lower(),reason="fixture",annotation=self.data)
        with self.assertRaises(ValueError):
            submit(self.pool,f,"fixture4",self.root)
        f["text"]=self.text
        self.send("first","fixture4")
        self.send("revise","fixture4")
        with self.assertRaises(ValueError):
            submit(self.pool,f,"fixture4",self.root)
        with connection(self.pool,self.root) as db:
            db.execute("UPDATE local.events SET body=replace(body,'fixture4','fixture8') WHERE id=?",(self.ident,))
            with self.assertRaises(ValueError):
                history(db,self.ident)

    def test_return_and_rejection(self):
        self.send("first","fixture4")
        self.send("second","fixture5")
        self.assertEqual(self.send("return","fixture6"),"pending_review")
        with self.assertRaises(ValueError):
            self.form("first","fixture4")
        with self.assertRaises(ValueError):
            submit(self.pool,self.form("reject","fixture8"),"fixture8",self.root)
        self.assertEqual(self.send("reject","fixture8"),"rejected")

    def test_invalid_spans(self):
        validate(dict(id=self.ident,pool=self.pool,text=self.text),self.data)
        for field,delta in [("segments",dict(text="شو")),("slots",dict(end=7)),
                            ("slots",dict(ownership="assigned")),("slots",dict(segment_id="s1",ownership="assigned")),
                            ("slots",dict(name="not_a_type"))]:
            a=copy.deepcopy(self.data)
            a[field][0].update(delta)
            with self.assertRaises(ValueError):
                self.send("first","fixture4",a)

    def test_semantic_diff(self):
        a=copy.deepcopy(self.data)
        a["slots"][0].update(slot_id="changed")
        self.assertEqual(differences(a,self.data),[])
        a["slots"][0].update(segment_id="s2",ownership="assigned")
        self.assertEqual(differences(a,self.data),["ownership"])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            register("training","شو؟ a🌱!",dict(self.meta,source="other",speaker="other",family="other"),"fixture0",self.root)
        for key in ("speaker","family","source"):
            with self.assertRaises(ValueError):
                register("evaluation","unrelated new words",dict(self.meta,source="other",speaker="other",family="other")|
                         {key:self.meta[key]},"fixture0",self.root)
        with self.assertRaises(ValueError):
            register("evaluation","different unrelated",dict(self.meta,origin="pilot"),"fixture0",self.root)
        with self.assertRaises(ValueError):
            register("training","different unrelated",dict(self.meta,consent=False),"fixture0",self.root)

    def test_empty_evaluation_blocked(self):
        with self.assertRaises(ValueError):
            freeze("fixture7",self.root)
        with self.assertRaises(ValueError):
            with connection("test",self.root):
                pass
        with connection("evaluation",self.root) as db:
            self.assertEqual(sum(summary(db)["counts"].values()),0)
            db.execute("INSERT INTO locks VALUES('seal','fixture')")
        with self.assertRaises(ValueError):
            self.send("first","fixture4")

    def test_support(self):
        pairs=reconstruct([self.data])
        self.assertEqual(pairs["ask_salary"]["major"],1)
        frozen=read(HERE/"references.json")["train_pairs"]
        self.assertEqual(frozen,read(P6/"intervention_lock.json")["train_pairs"])
        self.assertNotIn("major",frozen["ask_salary"])
