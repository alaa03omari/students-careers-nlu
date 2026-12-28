from .common import HERE,canonical,require,templates


def dialect_rows(train):
    lines = (HERE/"jordanian.txt").read_text("utf8").splitlines()
    keys = {canonical(x) for x in lines}
    require(len(keys)==len(lines)==48 and "" not in keys,"Expected 48 unique utterances")
    require(not keys.intersection(t for r in train for t in templates(r)),"Repeated template")
    return lines
