import unittest
from copy import deepcopy
from src.api.careers import Extraction, Semantics, align_extraction, align_segments, arabert, script_of
from src.data.v2_normalization import normalize_with_offsets
from src.data.careers.build import Index, forms, validate
from src.data.careers.review import approved_development, candidates, check, blank
from src.evaluation.careers import task_scores


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.row=next(candidates("train"))
        self.item=validate(self.row)

    def test_block_export(self):
        for split in ("train","validation","test"):
            with self.assertRaises(ValueError):
                approved_development(split)

    def test_blind(self):
        form=blank(self.row)
        self.assertNotIn("segments",form["record"])
        self.assertEqual(check(self.row,[]),"pending_review")

    def test_review_sequence(self):
        steps=["review_1","review_2","adjudicated","approved"]
        events=[dict(blank(self.row),record=self.row["record"],decision=s,reason="unit test",reviewer=str(i))
                for i,s in enumerate(steps)]
        self.assertEqual(check(self.row,events),"approved")
        with self.assertRaises(ValueError):
            check(self.row,[events[-1]])
        events[1]["reviewer"]="0"
        with self.assertRaises(ValueError):
            check(self.row,events)

    def test_immutable(self):
        event=dict(blank(self.row),record=deepcopy(self.row["record"]),reason="unit test",
                   reviewer="r",decision="review_1")
        event["record"]["text"]+="!"
        with self.assertRaises(ValueError):
            check(self.row,[event])

    def test_repeated_tasks_preserved(self):
        row=next(r for r in candidates("train") if len([s for s in r["record"]["segments"]
                 if s["intent"]=="ask_major_courses"])>1 or len(set(s["intent"] for s in
                 r["record"]["segments"]))<len(r["record"]["segments"]))
        item=validate(row)
        pred=deepcopy(row["record"])
        self.assertEqual(task_scores([item],{item.id:pred})["multi_intent"]["f1"],1)
        pred["segments"].pop()
        pred["emotion"]=None
        result=task_scores([item],{item.id:pred})
        self.assertEqual(result["multi_intent"]["fn"],1)
        self.assertIsNone(result["emotion"])

    def test_masked(self):
        def form(v):
            return forms(dict(text="where is "+v,slots=[dict(name="city",start=9,end=9+len(v))]))
        self.assertEqual(form("Paris")[1],form("London")[1])
        idx=Index()
        idx.add("admission requirements")
        self.assertTrue(idx.conflict("admission requirement",.70))

    def test_script(self):
        self.assertEqual(script_of("الطب 2026"),"arabic_script")
        self.assertEqual(script_of("shu 3amal"),"latin_script")
        self.assertEqual(script_of("هندسة AI"),"mixed_arabic_latin")

    def test_qwen(self):
        message="متحمس! أين أدرس؟"
        mapping = normalize_with_offsets(message)
        value = dict(segments=[dict(quote="متحمس!", intent="no_task", dialogue_act="statement"),
                               dict(quote="أين أدرس؟", intent="ask_university_info", dialogue_act="question")],
                     language="arabic", dialect="unknown")
        segments = align_segments(mapping, Semantics.model_validate(value))
        self.assertEqual(segments[1]["start"], 7)
        with self.assertRaises(ValueError):
            align_extraction(mapping, segments, Extraction(slots=[], emotion=[
                dict(label="excitement", evidence="متحمس"), dict(label="neutral", evidence="")]))
        value["segments"].pop()
        with self.assertRaises(ValueError):
            align_segments(mapping, Semantics.model_validate(value))

    def test_original_text(self):
        class Stub:
            def predict(self,text):
                return dict(intent="ask_university_info",normalized_text="عمان؟",
                            slots=[dict(start=0,end=4,name="city",value="عمان")])
        p=arabert(" عمّان؟ عمّان؟",Stub())
        self.assertEqual(len(p["segments"]),2)
        self.assertIsNone(p["emotion"])
        for slot in p["slots"]:
            self.assertEqual(" عمّان؟ عمّان؟"[slot["start"]:slot["end"]],"عمّان")
