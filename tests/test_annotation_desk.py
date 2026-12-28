"""Disposable protocol fixtures only. Never writes a live review or model output."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.annotation import desk as d
from experiments.phase7 import workflow as w


class AnnotationDeskTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()/"fixture"
        self.private = self.root.parent/"private"
        w.initialize(self.root)
        self.info = dict(origin="new_internal_human",source="source1",speaker="speaker1",family="family1",
                         consent=True,privacy_checked=True,fresh=True,independent=True)
        self.text = "🎓  شكراً"
        self.ident = w.register("development",self.text,self.info,"collector",self.root)

    def seat(self,actor="fixture1",action="first"):
        return d.Desk(self.root,self.private,"development",actor,action,[self.ident])

    def fixture(self):
        a = dict(language="arabic",dialect="unknown",orthography="unknown",script_style="arabic_script",
                 emotion=["gratitude"],comparisons=[],slots=[],segments=[dict(segment_id="s1",start=0,
                 end=len(self.text),text=self.text,intent="no_task",dialogue_act="thanks")])
        return d.Draft(version=0,annotation=a,reason="Synthetic fixture only",concern="",
                       evidence=[dict(start=3,end=8,quote=self.text[3:8],label="gratitude")])

    def package(self,seat,draft):
        result = seat.save(self.ident,draft,"prepare")
        path = next((seat.directory/result["folder"]).glob("*.json"))
        return w.read(path)

    def test_no_decisions_during_load_save_and_prepare(self):
        seat = self.seat()
        before = {p:w.digest(p) for p in self.root.rglob("*.db")}
        record = seat.load(self.ident)
        self.assertEqual(record["draft"]["annotation"],w.blank())
        self.assertEqual(record["text"],self.text)
        self.assertEqual(set(record),{"text","draft","id","revision"})
        with self.assertRaises(ValueError):
            seat.load(d.pilot_batch(1)[0])
        one = self.fixture()
        self.assertEqual(seat.save(self.ident,one,"save")["version"],1)
        saved = self.seat().load(self.ident)["draft"]
        self.assertEqual(saved["evidence"],one.evidence)
        with self.assertRaisesRegex(ValueError,"another tab"):
            seat.save(self.ident,one,"save")
        form = self.package(seat,d.Draft(**saved))
        self.assertIn(w.packed(one.evidence),form["reason"])
        self.assertEqual(form["annotation"],one.annotation)
        self.assertEqual(before,{p:w.digest(p) for p in self.root.rglob("*.db")})
        self.assertEqual(self.seat("fixture2").load(self.ident)["draft"]["version"],0)
        self.assertEqual(d.audit(self.root)["development"]["missing_labels"],21)

    def test_blind_second_then_distinct_adjudicator_and_no_approval_endpoint(self):
        seat = self.seat()
        f = self.package(seat,self.fixture())
        self.assertEqual(w.submit("development",f,"fixture1",self.root),"reviewed")
        with self.assertRaisesRegex(ValueError,"Stale"):
            seat.load(self.ident)
        with self.assertRaises(ValueError):
            self.seat("fixture1","second")
        second = self.seat("fixture2","second")
        r = second.load(self.ident)
        self.assertNotIn("reviews",r)
        self.assertEqual(r["draft"]["annotation"],w.blank())
        self.assertEqual(r["draft"]["reason"],"")
        other = self.fixture()
        other.annotation["dialect"]="msa"
        w.submit("development",self.package(second,other),"fixture2",self.root)
        with self.assertRaises(ValueError):
            self.seat("fixture2","adjudicate")
        adj = self.seat("fixture3","adjudicate")
        packet = adj.load(self.ident)
        self.assertEqual(packet["disagreements"],["dialect"])
        self.assertEqual(len(packet["reviews"]),2)
        self.assertEqual(packet["draft"]["annotation"],w.blank())
        self.assertIn(d.EVIDENCE,packet["reviews"][0]["reason"])
        form = self.package(adj,self.fixture())
        self.assertEqual(form["disagreements"],["dialect"])
        with self.assertRaises(ValueError):
            self.seat("fixture4","approve")
        self.assertEqual(d.audit(self.root)["development"]["approved"],0)

    def test_evidence_and_concerns_block_handoff(self):
        seat = self.seat()
        for evidence in [[],[dict(quote="wrong",label="gratitude",start=3,end=8)],
                         [dict(quote=self.text[3:8],label="gratitude",start=4,end=9)]]:
            a = self.fixture()
            a.evidence=evidence
            with self.assertRaises(ValueError):
                self.package(seat,a)
        a=self.fixture()
        a.concern="Fixture uncertainty"
        with self.assertRaises(ValueError):
            self.package(seat,a)
        report=seat.save(self.ident,a,"flag")
        note=w.read(seat.directory/report["folder"]/"concern.json")
        self.assertNotIn("annotation",note)
        self.assertNotIn("text",note)
        self.assertEqual(note["request"],"custodian_review_only")

    def test_exact_and_nullable(self):
        seat=self.seat()
        a=self.fixture()
        a.annotation["slots"]=[dict(slot_id="v1",name="city",value=self.text[3:8],start=3,end=8,
                                    ownership="ambiguous",segment_id="s1")]
        with self.assertRaises(ValueError):
            self.package(seat,a)
        a.annotation["slots"][0]["segment_id"]=None
        self.assertIsNone(self.package(seat,a)["annotation"]["slots"][0]["segment_id"])

    def test_pool_and_screening(self):
        self.assertEqual(d.evaluation_queue(self.root),[])
        with self.assertRaises(ValueError):
            d.Desk(self.root,self.private,"test","fixture1","first",[self.ident])
        with self.assertRaises(ValueError):
            d.Desk(self.root,self.private,"evaluation","fixture1","first",[self.ident])
        with self.assertRaises(ValueError):
            self.seat("collector")
        text = "Entirely temporary eligibility fixture xyz"
        ident = w.register("evaluation",text,dict(self.info,source="othercase",speaker="otherwho",
                           family="otherfamily"),"collector",self.root)
        with self.assertRaisesRegex(ValueError,"screening"):
            d.evaluation_queue(self.root)
        proof = self.root.parent/"screen.json"
        checks = dict.fromkeys(d.CHECKS,True)
        def write(clear):
            proof.write_text(json.dumps({ident:dict(checks,prompt_clear=clear,source_sha256=w.sha(text),
                                                  custodian="fixture9")}),encoding="utf8")
        with patch.object(d,"exclusions",return_value=set()):
            write(False)
            self.assertEqual(d.evaluation_queue(self.root,proof),[])
            write(True)
            self.assertEqual(d.evaluation_queue(self.root,proof),[(ident,"evaluation",2,"first")])
        with patch.object(d,"exclusions",return_value={w.sha(w.canonical(text))}):
            with self.assertRaisesRegex(ValueError,"Historical"):
                d.evaluation_queue(self.root,proof)
        with w.connection("evaluation",self.root) as db:
            db.execute("INSERT INTO locks VALUES('seal','fixture')")
        with self.assertRaisesRegex(ValueError,"sealed"):
            d.evaluation_queue(self.root,proof)

    def test_http_scope_and_optimistic_version(self):
        app=d.application(self.seat(),"localkey",8765)
        session=TestClient(app,base_url="http://127.0.0.1:8765")
        self.addCleanup(session.close)
        endpoint="/desk/record/"+self.ident
        self.assertEqual(session.get(endpoint).status_code,403)
        session.headers["x-assignment"]="localkey"
        self.assertEqual(session.get(endpoint,headers={"Origin":"https://example.org"}).status_code,403)
        self.assertEqual(session.get(endpoint,headers={"Host":"example.org"}).status_code,403)
        res=session.get(endpoint)
        self.assertEqual(res.headers["Cache-Control"],"no-store")
        body=res.json()["draft"]
        self.assertEqual(session.post(endpoint+"/save",json=body).status_code,200)
        self.assertEqual(session.post(endpoint+"/save",json=body).status_code,409)
        self.assertEqual(session.post(endpoint+"/save",json=dict(body,actor="other")).status_code,422)
        self.assertEqual(session.post(endpoint+"/approve",json=body).status_code,409)
        self.assertEqual(session.post("/analyze",json={}).status_code,404)
        self.assertEqual(session.get("/desk/record/other").status_code,409)
        self.assertEqual(session.get("/docs").status_code,404)
        self.assertEqual(session.get("/openapi.json").status_code,404)
        self.assertEqual(session.get("/review/queue/train").status_code,404)
