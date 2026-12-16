"""Run from project: python -m scripts.ablate_selection"""
import csv
import hashlib
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from src.modules import selection as sel


def read(name):
    return json.loads(Path("outputs", name).read_text(encoding="utf-8-sig"))


def scale(x):
    return (x-x.min()) / np.ptp(x) if np.ptp(x) else np.ones_like(x)


def main(refresh=False):
    original = read("selection.json")["Greedy"]
    query, k = original["query"], original["count"]
    if refresh:
        from src.modules.assessment import assess_photos
        album = assess_photos(sorted(Path("photos").glob("*.jpg")), vision=False)
        failures = [r["error"] for r in album if r["status"] == "error"]
        if failures:
            raise RuntimeError(failures[0])
    else:
        album = read("album.json")
    rows = list({r["image_id"]: r for r in album
                 if r.get("aesthetic_score") is not None and Path(r["image_path"]).is_file()}.values())
    paths = [Path(r["image_path"]) for r in rows]
    for r,p in zip(rows, paths):
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["image_id"]:
            raise ValueError(f"Reassess changed image: {p}")
    n = len(rows)
    names = [p.stem for p in paths]
    out = Path("outputs/ablation_" + str(n) if refresh else "outputs/ablation")
    out.mkdir(exist_ok=True)
    if refresh:
        original = sel.select_photos(rows, query=query, count=k)
        (out/"album.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
        (out/"selection.json").write_text(json.dumps({"Greedy":original},ensure_ascii=False,indent=2),encoding="utf8")
    def save(file, header, data):
        with (out/file).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)

    feats = [sel._image_vector(r) for r in rows]
    text = sel._text_vector(query)
    raw = np.array([float(r["aesthetic_score"]) for r in rows])
    rel = np.array([float(v @ text) for v in feats])
    sims = np.array([[float(v @ u) for u in feats] for v in feats])
    q, rn = scale(raw), scale(rel)
    rank = sorted(range(n), key=lambda i:-rel[i])
    save("similarity.csv", ["image"]+names, ([names[i]]+list(sims[i]) for i in range(n)))
    save("photos.csv", ["file","AP","Q","cos","R","topic_rank","id"],
         ([paths[i],raw[i],q[i],rel[i],rn[i],rank.index(i)+1,rows[i]["image_id"]] for i in rank))
    print("topic rank", [(names[i],round(float(rel[i]),4)) for i in rank])
    variants = {
        "A": (.5,.3,.2,False,False),
        "B": (.35,.5,.15,False,False),
        "C": (.5,.3,.2,True,False),
        "D": (.5,.3,0,False,False),
        "E": (.35,.5,.15,True,True),
        "F": (.5,.3,.2,False,True),
        "G": (.35,.5,.15,True,False),
        "H": (.35,.3,.2,False,False),
    }
    trace, summary = [], []
    board = Image.new("RGB",(90+k*185, len(variants)*164),"white")
    draw = ImageDraw.Draw(board)
    for j,(tag,(a,b,c,norm,gate)) in enumerate(variants.items()):
        pool = [i for i in range(n) if not gate or i in rank[:2*k]]
        selected = []
        for step in range(1,k+1):
            scores = {}
            for i in pool:
                nearest = max(selected,key=lambda h:sims[i,h],default=None)
                d = sims[i,nearest] if nearest is not None else 0.
                x,y,z = a*q[i], b*(rn if norm else rel)[i], -c*d
                scores[i] = (x+y+z,x,y,z,d,names[nearest] if nearest is not None else "")
            order = sorted(pool,key=lambda i:-scores[i][0])
            winner = order[0]
            for pos,i in enumerate(order,1):
                trace.append([tag,step,pos,paths[i].name,*scores[i]])
                if tag=="A" and step==3 and (pos<=4 or names[i] in ("01","04","15")):
                    print(pos, names[i], [round(float(t),6) for t in scores[i][:-1]],scores[i][-1])
            if tag=="A":
                ref = original["selected"][step-1]
                if rows[winner]["image_id"] != ref["image_id"] or abs(scores[winner][0]-ref["selection_score"])>1e-5:
                    raise ValueError(f"Original differs at step {step}: {names[winner]} {scores[winner][0]} vs {ref}")
            selected.append(winner)
            pool.remove(winner)
        metrics = [raw[selected].mean(),rel[selected].mean(),np.mean([sims[i,h] for i,h in combinations(selected,2)])]
        entry = [tag," / ".join(names[i] for i in selected),*[round(float(t),6) for t in metrics],a,b,c,norm,gate]
        print(entry)
        summary.append(entry)
        draw.text((24,j*164+64),tag,fill="black",font_size=26)
        for col,i in enumerate(selected):
            with Image.open(paths[i]) as im:
                tile=ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(180,132))
            left = 90+185*col
            board.paste(tile,(left+(180-tile.width)//2,j*164+(132-tile.height)//2))
            draw.text((left+64,j*164+135),paths[i].name,fill="black",font_size=14)
    board.save(out/"comparison.jpg",quality=92)
    save("rounds.csv",["method","round","rank","file","total","quality_term","topic_term","diversity_term","max_cos","nearest"],trace)
    save("summary.csv",["method","order","mean_AP","mean_topic_cos","mean_pair_cos","a","b","c","normalize_topic","top_2k"],summary)
    (out/"settings.json").write_text(json.dumps(dict(query=query,k=k,n=n,model=sel.CLIP_MODEL,variants=variants),ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-jpg", action="store_true", help="Reassess photos/*.jpg locally into outputs/ablation_N")
    main(parser.parse_args().refresh_jpg)
