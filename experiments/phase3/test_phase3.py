import itertools
import unittest
import numpy as np

from .decode import BIO, raw_spans, variants, viterbi
from .dataset import generate,validate,describe,verify,MARK


class DecoderTests(unittest.TestCase):
    def test_global_path_and_orphan(self):
        x = np.full((2,len(BIO)),-50.)
        x[0,0] = 5
        x[0,1] = 4
        x[1,2] = 10
        x[1,0] = 1
        results,bad,invalid = variants(x,"ab")
        self.assertEqual((bad,invalid),(1,0))
        self.assertEqual(results["raw"],set())
        self.assertEqual(results["repaired"],{("major",1,2)})
        self.assertEqual(results["constrained"],{("major",0,2)})

    def test_whitespace_unicode_and_adjacent(self):
        text = "🙂ا ب ج"
        x = np.full((len(text),len(BIO)),-100.)
        x[np.arange(len(text)),[0,1,2,2,0,1]] = 10
        self.assertEqual(variants(x,text)[0]["constrained"],{("major",1,4),("major",5,6)})
        x = np.zeros((3,len(BIO)))
        x[:,1] = 5
        self.assertEqual(viterbi(x,"xy "),[1,1,0])

    def test_exhaustive_short_paths(self):
        for text in ("abc","a c"," ab","ab "):
            x = np.random.default_rng(17).normal(size=(3,len(BIO)))
            def valid(tags):
                for i,t in enumerate(tags):
                    if BIO[t].startswith("I-") and (not i or tags[i-1] not in (t-1,t)):
                        return False
                    if t and text[i].isspace() and (BIO[t].startswith("B-") or i==2 or tags[i+1]!=t):
                        return False
                return True
            options = itertools.product(range(len(BIO)),repeat=3)
            best = max(filter(valid,options),key=lambda p:sum(x[i,t] for i,t in enumerate(p)))
            self.assertEqual(tuple(viterbi(x,text)),best)

    def test_bad_paths(self):
        self.assertEqual(raw_spans([1,4,4,0,2])[1],2)
        with self.assertRaises(ValueError):
            viterbi(np.zeros((2,len(BIO))),"a")


class DataTests(unittest.TestCase):
    def test_pinned(self):
        verify()

    def test_split_separation(self):
        data = {s:list(generate(s)) for s in ("train","challenge")}
        data["validation"] = []
        validate(data)
        for split in ("train","challenge"):
            self.assertTrue(all(r["designation"]==MARK for r in data[split]))
            self.assertEqual(describe(data[split]),describe(list(generate(split))))
        data["validation"].append(data["train"][0])
        with self.assertRaises(ValueError):
            validate(data)

    def test_attachment(self):
        from .evaluate import attach
        import torch
        spans = {("city",0,2),("city",3,5),("major",1,4)}
        segs = [(0,2,1,2),(3,5,2,3)]
        e = dict(pos=[1,1,1,2,2])
        x = torch.tensor([[0.,0.],[1.,1.],[-1.,-1.]])
        links = attach(spans,segs,e,x)
        self.assertEqual(links,{("city",0,2,(0,2)),("city",3,5,None),("major",1,4,"unresolved")})

    def test_nullable_target(self):
        from .train import supervision
        r = dict(segments=[dict(segment_id="s",start=0,end=4)],
                 slots=[dict(segment_id=None,start=0,end=1),dict(segment_id="s",start=2,end=4)])
        e = dict(ranges=[(1,3)],pos=[1,1,2,2])
        self.assertEqual([s[-1] for s in supervision(r,e)],[0.,1.])
        r["slots"][0]["segment_id"] = "other"
        with self.assertRaises(ValueError):
            supervision(r,e)
