"""BIO Viterbi with no transition into an orphan I and no whitespace edges."""
import numpy as np
from experiments.marbert_weak.candidates import BIO,decode

N = len(BIO)
STARTS = [i for i,t in enumerate(BIO) if t.startswith("B-")]
INSIDES = [i for i,t in enumerate(BIO) if t.startswith("I-")]


def transition(space_before):
    matrix = np.full((N,N),-np.inf)
    matrix[:,[0,*STARTS]] = 0
    if space_before:
        matrix[INSIDES,:] = -np.inf
    for i in INSIDES:
        matrix[i-1:i+1,i] = 0
    return matrix


TRANSITIONS = (transition(False),transition(True))


def viterbi(emissions,text):
    scores = np.asarray(emissions,dtype=np.float64)
    if scores.shape != (len(text),N) or not text or not np.isfinite(scores).all():
        raise ValueError("Expected finite BIO emissions per original character")
    dp = np.full(N,-np.inf)
    dp[0] = 0
    back = []
    for i,ch in enumerate(text):
        paths = dp[:,None]+TRANSITIONS[int(i>0 and text[i-1].isspace())]
        back.append(paths.argmax(0))
        dp = paths.max(0)+scores[i]
        if ch.isspace():
            dp[STARTS] = -np.inf
    last = 0 if text[-1].isspace() else int(dp.argmax())
    path = [last]
    for pred in reversed(back[1:]):
        path.append(int(pred[path[-1]]))
    return path[::-1]


def raw_spans(tags):
    # A literal B starts a mention. Only consecutive matching I tags extend it.
    # Raw invalid I positions have no implicit B and do not yield an entity.
    spans = set()
    bad = 0
    for i,t in enumerate(tags):
        if t in INSIDES and (i==0 or tags[i-1] not in (t-1,t)):
            bad += 1
        if t in STARTS:
            end = i+1
            while end<len(tags) and tags[end]==t+1:
                end += 1
            spans.add((BIO[t][2:],i,end))
    return spans,bad


def variants(emissions,text):
    tags = np.asarray(emissions).argmax(-1).tolist()
    raw,bad = raw_spans(tags)
    forced = viterbi(emissions,text)
    spans,invalid = raw_spans(forced)
    if invalid or any(text[a:b].strip()!=text[a:b] for _,a,b in spans):
        raise ValueError("Illegal decoded path")
    return dict(raw=raw,repaired=decode(tags),constrained=spans),bad,invalid
