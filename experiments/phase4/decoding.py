"""Fixed rules. Emissions are scored at original Unicode positions, never rewritten."""
import numpy as np
from experiments.phase3.decode import raw_spans, STARTS, INSIDES, TRANSITIONS, N
from experiments.marbert_weak.candidates import BIO,decode
from .common import SLOTS,require

MID = np.full((N,N),-np.inf)
MID[0,0] = 0
for inside in INSIDES:
    MID[inside-1:inside+1,inside] = 0
CLASS = [SLOTS.index(BIO[i][2:]) for i in range(1,N)]


def latin(ch):
    return ch.isascii() and ch.isalnum()


def word_path(emissions,text,prior=None):
    # Prior is fixed before scoring and derived exclusively from predicted segments.
    scores = np.asarray(emissions,dtype=np.float64).copy()
    require(len(text)>0 and scores.shape==(len(text),N),"Offset shape mismatch")
    scores[:,STARTS] -= 1.5
    scores[:,INSIDES] -= .15
    if prior is not None:
        scores[:,1:] += .35*np.clip(prior,-4.,4.)[CLASS]
    dp = np.full(N,-np.inf)
    dp[0] = 0
    back = []
    for i,ch in enumerate(text):
        mid = i and latin(ch) and latin(text[i-1])
        transition = MID if mid else TRANSITIONS[int(i>0 and text[i-1].isspace())]
        paths = dp[:,None]+transition
        back.append(paths.argmax(0))
        dp = paths.max(0)+scores[i]
        if ch.isspace():
            dp[STARTS] = -np.inf
    path = [0 if text[-1].isspace() else int(dp.argmax())]
    for pred in reversed(back[1:]):
        path.append(int(pred[path[-1]]))
    return path[::-1]


def segmented(emissions,text,segments,presence=None):
    spans = set()
    for x,y,i,j in segments:
        prior = None if presence is None else presence[i:j].mean(0)
        path = word_path(emissions[x:y],text[x:y],prior)
        found,bad = raw_spans(path)
        require(not bad,"Illegal BIO")
        spans.update((n,a+x,b+x) for n,a,b in found)
    return spans


def decode_all(emissions,text,segments,constrained,presence=None):
    raw = emissions.argmax(1).tolist()
    literal,bad = raw_spans(raw)
    segment = segmented(emissions,text,segments)
    gated = segment if presence is None else segmented(emissions,text,segments,presence)
    return dict(raw=literal,repaired=decode(raw),constrained=constrained,segment=segment,gated=gated),bad
