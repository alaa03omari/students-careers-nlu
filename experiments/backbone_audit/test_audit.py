import unittest

from experiments.marbert_weak.candidates import BIO, decode, encode, vocabulary
from .alignment import check, containing, owner_keys, predicted_links
from .common import BASE, ARABERT, verify


def fixture():
    text = "🙂 شُكرًا! وبعمّان New York."
    start = text.index("وب")
    segments = [dict(start=0,end=start-1,segment_id="a",intent="no_task",dialogue_act="thanks"),
                dict(start=start,end=len(text),segment_id="b",intent="ask_salary",dialogue_act="question")]
    slots = [dict(start=text.index(x),end=text.index(x)+len(x),name="city",value=x,segment_id="b")
             for x in ("عمّان","New York")]
    return dict(text=text,slots=slots,segments=segments,dialect="unknown")


class Audit(unittest.TestCase):
    def test_integrity(self):
        verify()

    def test_unicode_and_spaces(self):
        from transformers import BertTokenizerFast
        for path in (BASE,ARABERT):
            tok = BertTokenizerFast.from_pretrained(path,local_files_only=True)
            r = fixture()
            e = encode(r,tok,vocabulary([r]))
            self.assertEqual(check([r],[e],tok)["unique_owner_match"],2)
            self.assertEqual({r["text"][a:b] for _,a,b in decode(e["bio"])},{"عمّان","New York"})
            r["slots"][0]["value"] = "عمان"
            with self.assertRaisesRegex(ValueError,"slice mismatch"):
                check([r],[e],tok)

    def test_null_ownership_is_not_containment(self):
        r = fixture()
        r["slots"][0]["segment_id"] = None
        self.assertIn(None, [o for _,_,_,o in owner_keys(r)])
        self.assertEqual(len(containing([(0,10)],1,3)),1)

    def test_wrong_owner(self):
        r = fixture()
        r["slots"][0]["segment_id"] = "a"
        with self.assertRaisesRegex(ValueError,"Invalid owner"):
            owner_keys(r)

    def test_no_implicit_crossing_assignment(self):
        self.assertEqual(containing([(0,2),(2,6)],1,4),[])
        self.assertEqual(containing([(0,2),(2,6)],2,6),[(2,6)])

    def test_repairs_and_segment_mismatch(self):
        r = dict(text="abc ",segments=[dict(segment_id="a",start=0,end=4)],
                 slots=[dict(segment_id="a",start=0,end=2,name="city")])
        item = dict(slots=(set(),{("city",0,2)}),segments=(set(),{("segment",1,2)}))
        c = predicted_links(r,dict(ranges=[(1,3)]),item,[BIO.index("I-city"),BIO.index("I-city"),0,0],
                            [(0,0),(0,2),(2,4),(0,0)])
        self.assertEqual(c["orphan_I"],1)
        self.assertEqual(c["matched"],0)
        self.assertEqual(c["unique_containment"],1)
