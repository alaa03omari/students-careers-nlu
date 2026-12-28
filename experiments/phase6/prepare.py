"""Offline preflight before any gradient updates."""
from itertools import product
import re
import json
from experiments.phase5.overlap import check_structure
from experiments.marbert_weak.candidates import load
from .common import *


def main():
    safe_bank()
    if not (HERE/"prior.json").exists():
        save(HERE/"prior.json",**historical())
    require(digest(REF/"fingerprints.json")==LOCK,"Historical drift")
    _,stats = load()
    src = partition("train")
    val = partition("validation")
    static = project()
    checks = audit(static,val)
    design = read(REF/"design.json")
    require(checks==design["checks"] and describe(val)==design["validation"],"Exposure or view drift")
    held = {canonical(s["value"]) for r in val for s in r["slots"]}
    probe = re.compile(r"(?<!\w)(?:"+"|".join(map(re.escape,sorted(held)))+r")(?!\w)")
    pool = {canonical(t) for group in bank().values() for row in group for t in row}
    for lex in [context.EN,context.LEX]:
        for terms in lex.values():
            pool.update(canonical(" ".join(p)) for p in product(*(z.split("|") for z in terms)))
    require(not any(probe.search(x) for x in pool),"Replacement list exposure")
    aux = dialect_rows(static)
    held_forms = {t for row in val for t in templates(row)}
    require(not held_forms.intersection(map(canonical,aux)),"Aux template")
    with (HERE/"provenance.jsonl").open("x",encoding="utf8") as f:
        for epoch in range(6):
            rows = list(views(static,epoch)) if epoch else static
            require(len(set(canonical(x["text"]) for x in rows+val)|set(map(canonical,aux)))==1944+302+48,
                    "Duplicate or shared record")
            for i,(r,s) in enumerate(zip(rows,src,strict=True)):
                check_structure(s,r)
                print(json.dumps(dict(designation=MARK,view=epoch,index=i,source_id=s["id"],source_sha=signatures(s),
                      source="authored" if i>=1404 else "internal",projected_id=r["id"],row_sha=signatures(r),
                      changed_ids=[x["slot_id"] for x,y in zip(r["slots"],sorted(s["slots"],key=lambda z:z["start"]),strict=True)
                                   if x["value"]!=y["value"]])),file=f)
    save(HERE/"overlap.json",replay=checks,original_development=stats,verified_pool=len(pool),
         matched_phase5=True,duplicate_per_view=0,held_in_replacement_pool=0,validation=describe(val),
         inherited_exact_view_audit=read(REF/"overlap.json"),provenance_sha=digest(HERE/"provenance.jsonl"),
         protocol=digest(HERE/"protocol.md"),prior=digest(HERE/"prior.json"))
    print(MARK,"All six views match. No shared values, messages, masked templates or pool exposure.")


if __name__=="__main__":
    main()
