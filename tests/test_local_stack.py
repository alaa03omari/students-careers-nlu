"""Synthetic, offline checks. No checkpoint, real review store or service needed."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.api import careers as api
from src.models import local_stack as stack, supervised
from src.evaluation import local_diagnostics as diag


class DiagnosticTests(unittest.TestCase):
    def test_asset_tamper_and_missing(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"fixture"
            with self.assertRaises(stack.AssetError):
                stack.verify(file,"0"*64)
            file.write_bytes(b"wrong")
            with self.assertRaises(stack.AssetError):
                stack.verify(file,"0"*64)

    def test_exact_emotion_mapping(self):
        scores = dict(nervousness=.99, joy=.99, annoyance=.98, neutral=.95)
        self.assertEqual(stack.map_emotions(scores),[dict(label="unknown",evidence=None)])
        scores.update(gratitude=.85, anger=.7, excitement=.499)
        self.assertEqual(stack.map_emotions(scores),[dict(label=k,evidence=None) for k in ("gratitude","anger")])
        self.assertEqual(stack.map_emotions({"neutral":.5})[0]["label"],"neutral")

    def test_language_is_not_orthography(self):
        def detect(text,lid):
            return stack.language_axes(text,api.script_of(text),"jordanian",[(lid,.95)])
        a = detect("shu biddi a3mel?","en")
        self.assertEqual((a["language"],a["orthography"]),("arabic","arabizi"))
        self.assertEqual(detect("Hey","en")["language"],"unknown")
        self.assertEqual(detect("كم رسوم MBA","ar")["language"],"arabic")
        self.assertEqual(detect("وين الجامعة how much is tuition","en")["language"],"mixed")
        self.assertEqual(detect("What is the salary?","en")["dialect"],"not_applicable")
        self.assertEqual(detect("كم راتبه","arz")["dialect"],"jordanian")

    def test_source_and_repeated_intents(self):
        text="  📚 كم؟  كم؟  "
        offsets=[(0,0),(2,3),(4,6),(6,7),(9,11),(11,12),(0,0)]
        out=dict(boundary=torch.tensor([[1.,0.]]*7),intent=torch.ones(7,1),act=torch.ones(7,1))
        out["boundary"][4,1]=2
        segs,_,_=stack.semantic_segments(text,offsets,out,dict(intent=["ask_salary"],act=["question"]))
        self.assertEqual([s["value"] for s in segs],["📚 كم؟","كم؟"])
        self.assertEqual([s["start"] for s in segs],[2,9])
        self.assertEqual([s["intent"] for s in segs],["ask_salary"]*2)

    def test_length_and_offset_guards(self):
        for offsets,expected in (([(0,0)]*513,stack.LengthError), ([(0,0),(0,2),(1,2),(0,0)],ValueError)):
            with self.assertRaises(expected):
                stack.encode_input("aa",lambda *a,**k:dict(offset_mapping=offsets),{},"cpu")

    def test_null_owner_cannot_cross_segment(self):
        text="one two"
        segments=[dict(segment_id="s1",start=0,end=3),dict(segment_id="s2",start=4,end=7)]
        tokens=api.tokenize_for_extraction(text,segments)
        extraction=api.TokenExtraction(slots=[dict(start_token=tokens[0]["id"],end_token=tokens[-1]["id"],
                                                  name="major",segment_id=None)],emotion="neutral")
        with self.assertRaises(ValueError):
            api.align_token_extraction(api.normalize_with_offsets(text),segments,tokens,extraction)
        extraction.slots[0].end_token=tokens[0]["id"]
        slots,_=api.align_token_extraction(api.normalize_with_offsets(text),segments,tokens,extraction)
        self.assertIsNone(slots[0]["segment_id"])

    def test_oom_fallback(self):
        with patch.object(stack,"device_for",return_value="cuda"),patch.object(torch.cuda,"empty_cache"):
            def once(*,device):
                if device=="cuda":
                    raise torch.cuda.OutOfMemoryError()
                return "ok"
            self.assertEqual(stack.sequential(once,"auto"),("ok","cpu"))
        with patch.object(torch.cuda,"is_available",return_value=False):
            self.assertEqual(stack.device_for("cuda"),"cpu")

    def test_missing_auxiliaries_are_explicit(self):
        with (patch.object(stack,"marbert",return_value={"dialect":"msa"}),
              patch.object(stack,"language_baseline",side_effect=stack.AssetError()),
              patch.object(stack,"emotions",side_effect=stack.LengthError())):
            result=stack.analyze("hello world","latin_script",requested="cpu")
        self.assertIsNone(result["emotion"])
        self.assertEqual(result["language"],"unknown")
        self.assertEqual(result["warnings"],["language_model_unavailable","emotion_token_limit"])

    def test_contract_and_isolated_errors(self):
        app=FastAPI()
        app.include_router(api.router)
        client=TestClient(app)
        text="  hey!  "
        def run(model):
            return client.post("/analyze",json=dict(model=model,text=text)).json()
        output = dict(segments=[dict(segment_id="s1", start=2, end=6, value="hey!",
                                     intent="no_task", dialogue_act="greeting")], slots=[])
        with (patch.object(stack,"analyze",side_effect=[dict(output,reference="C"),stack.LengthError(),stack.AssetError()]) as local,
              patch.object(api,"qwen",return_value=output) as qwen):
            self.assertEqual(run("marbert_control")["results"][0]["prediction"]["reference"],"C")
            local.assert_called_once_with(text,"latin_script",filtered=False)
            result=run("marbert_qwen")
            self.assertEqual(result["text"],text)
            self.assertEqual([r["error"] for r in result["results"]],["input_too_long",None])
            qwen.assert_called_once_with(text)
            self.assertEqual(run("marbert")["results"][0]["error"],"asset_unavailable")

    def test_scoring_includes_failed_requests_and_null(self):
        rows=[dict(case=k,prediction=copy.deepcopy(p),latency_ms=1) for k,(_,p) in diag.PROBES.items()]
        self.assertEqual(diag.summarize(rows)["hits"]["full"],len(rows))
        shared=next(r for r in rows if r["case"]=="shared")
        shared["prediction"]["slots"][0]["segment_id"]="s1"
        rows[0]["prediction"]=None
        stats=diag.summarize(rows)
        self.assertEqual(stats["hits"]["full"],len(rows)-2)
        self.assertEqual(stats["micro"]["nullable"]["f1"],0.)
        self.assertEqual(stats["micro"]["slots"]["tp"],stats["micro"]["owned"]["tp"]+1)

    def test_no_training_or_record_discovery(self):
        with patch.object(supervised.sqlite3,"connect") as connect:
            with self.assertRaises(PermissionError):
                supervised.train_in_memory()
            connect.assert_not_called()
        for pool,origin in (("development","new_internal_human"),("training","pilot"),("training","imported")):
            with self.assertRaisesRegex(ValueError,"Ineligible"):
                supervised.checked_annotation(dict(pool=pool,provenance=dict(origin=origin)),[],None)
