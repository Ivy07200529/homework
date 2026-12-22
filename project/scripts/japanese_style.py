"""Local experiment 2: python -m scripts.japanese_style"""
import csv
import json
import math
import hashlib
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from src import ROOT
from src.assess import EXTENSIONS
from src.modules.assessment import assess_photos, write_json
from src.modules.selection import _text_vector, _image_vector
from src.modules.local_selection import LocalSelection
from src.select import export

def main():
    old = json.loads(Path("outputs/album_v2.json").read_text(encoding="utf-8-sig"))
    lookup = {r["image_id"]:r for r in old}
    rows = []
    seen = set()
    for p in sorted(Path("photos").rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        with p.open("rb") as f:
            uid = hashlib.file_digest(f,"sha256").hexdigest()
        if uid in seen:
            continue
        seen.add(uid)
        row = lookup.get(uid) or assess_photos([p],vision=False)[0]
        if row.get("aesthetic_score") is None:
            raise ValueError((p,row.get("error")))
        rows.append(dict(row,image_path=str(p)))
    out = Path("outputs")/f"groups_japanese_{len(rows)}"
    out.mkdir(exist_ok=True)
    print("pool",len(rows),"local only",[r["image_path"] for r in rows if r["status"]!="ok"],flush=True)
    write_json(out/"album.json",rows)
    task=json.loads((ROOT / "docs" / "examples" / "groups.json").read_text(encoding="utf-8-sig"))
    name="日系清新摄影"
    desc="柔和自然光、清淡色彩、通透且有日常生活感的照片"
    query = _text_vector(name+"，"+desc)
    ranked = sorted([(float(_image_vector(r) @ query),r) for r in rows],key=lambda pair:-pair[0])
    limit=max(2,math.ceil(len(rows)/4))
    task["groups"][2]=dict(theme=name,description=desc,count=2,filters={"allowed_ids":[r["image_id"] for _,r in ranked[:limit]]})
    write_json(out/"request.json",task)
    with (out/"style_rank.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["rank","file","cos","eligible","AP"])
        for n,(score,r) in enumerate(ranked,1):
            w.writerow([n,r["image_path"],score,n<=limit,r["aesthetic_score"]])
            if n<=limit: print(n,r["image_path"],round(score,4),r["aesthetic_score"])
    from time import perf_counter
    job=LocalSelection(rows,task)
    results={}
    for key in ("random","top_k","fixed_g","adaptive"):
        start=perf_counter()
        result=job.run(key,diagnostics=True)
        result["seconds"]=perf_counter()-start
        print(key,result["status"],[(x["group"],x["image_path"]) for x in result["selected"]],result.get("metrics"),result["unmet_constraints"])
        if result["status"]=="success":
            assert len(set(result["selected_ids"]))==6 and list(result["group_counts"].values())==[2,2,2]
        results[key]=result
    export(out,results)
    print(out.as_posix())

if __name__=="__main__":
    main()
