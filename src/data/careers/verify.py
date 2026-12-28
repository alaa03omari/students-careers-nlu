"""Custodian-only snapshot verification. Emit aggregates, never texts or IDs."""
from collections import Counter, defaultdict
from itertools import chain
import json
from .build import DEV, TARGET, audit, canonical
from .review import candidates


def cross_split_words(rows):
    by_word=defaultdict(list)
    seen=[]
    maximum={}
    flags=Counter()
    for row in rows:
        r=row["record"]
        words=set(canonical(r["text"]).split())
        split=r["split"]
        hits=Counter(i for word in words for i in by_word[word])
        for index,common in hits.items():
            other,size=seen[index]
            if other==split:
                continue
            ratio=common/(len(words)+size-common)
            pair=other+"-"+split
            maximum[pair]=max(maximum.get(pair,0),ratio)
            if ratio>=.80:
                flags[pair]+=1
        for word in words:
            by_word[word].append(len(seen))
        seen.append((split,len(words)))
    if flags:
        raise ValueError("Review cross-split similarity before release")
    return maximum


if __name__=="__main__":
    expected=json.loads((DEV/"summary.json").read_text(encoding="utf8"))
    items=list(chain.from_iterable(candidates(partition) for partition in TARGET))
    actual=audit(items)
    if any(actual[key]!=expected[key] for key in actual):
        raise ValueError("Build summary disagrees with stored candidate batches")
    print("Verified",len(items),"messages. Highest cross-split word Jaccard:",cross_split_words(items))
