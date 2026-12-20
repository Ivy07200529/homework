"""Run V2 local selection and export comparable results."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps
from src import ROOT
from src.assess import EXTENSIONS
from src.modules.assessment import assess_photos, write_json
from src.modules.local_selection import LocalSelection

EXAMPLE_REQUESTS = ROOT / "docs" / "examples"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def request_path(path: Path | None) -> Path:
    if path is None:
        return EXAMPLE_REQUESTS / "nature.json"
    old_directory = ROOT / "examples"
    if not path.exists() and path.resolve().parent == old_directory:
        moved = EXAMPLE_REQUESTS / path.name
        if moved.suffix == ".json" and moved.is_file():
            return moved
    return path


def get_rows(args):
    if args.assessments:
        data = load(args.assessments)
        if not isinstance(data, list):
            raise ValueError("请输入第一部分的 JSON 数组")
        return data
    paths = sorted(p for p in args.photos.rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError("输入目录没有照片")
    return assess_photos(paths, vision=False)


def export(out, results):
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "results.json", results)
    with (out/"summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method","status","order","mean_AP","mean_topic","mean_pair_cos",
                         "seconds","pending","problems"])
        for method,r in results.items():
            m = r.get("metrics", {})
            writer.writerow([method,r["status"]," / ".join(Path(p["image_path"]).name for p in r["selected"]),
                             m.get("mean_AP"),m.get("mean_topic"),m.get("mean_pair_cos"),
                             r["seconds"],len(r["pending_reviews"]),"；".join(r["unmet_constraints"])])
    with (out/"details.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        fields = ["group","image_path","aesthetic_score","quality","topic_similarity",
                  "relevance","similarity","selection_score","reason","image_id"]
        writer.writerow(["method","order",*fields])
        for method,r in results.items():
            for i,p in enumerate(r["selected"],1):
                writer.writerow([method,i,*[p[field] for field in fields]])
    k = max(len(r["selected"]) for r in results.values())
    columns = min(6,max(k,1))
    height = max(1,(k+columns-1)//columns)*180 + 34
    board = Image.new("RGB",(max(380,columns*202),height*len(results)),"white")
    draw = ImageDraw.Draw(board)
    for j,(method,r) in enumerate(results.items()):
        y = j*height
        draw.text((8,y+4),method+"  /  "+r["status"],fill="black",font_size=18)
        for idx,p in enumerate(r["selected"]):
            x = idx%columns*202
            top = y+32+idx//columns*180
            with Image.open(p["image_path"]) as source:
                tile = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"),(196,148))
            board.paste(tile,(x+(202-tile.width)//2,top+(148-tile.height)//2))
            name = Path(p["image_path"]).name
            label = name if name.isascii() and len(name)<15 else p["image_id"][:9]
            draw.text((x+5,top+151),f"{idx+1}. {label}  AP {p['aesthetic_score']:.2f}",
                      fill="black",font_size=13)
    board.save(out/"comparison.jpg",quality=92)


def main():
    parser = argparse.ArgumentParser(description="PhotoCurator V2.3 智能选片")
    parser.add_argument("--mode", choices=["local","text","fusion","vision"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assessments",type=Path,help="第一部分分析结果 JSON")
    source.add_argument("--photos",type=Path,help="仅使用本地 AP 评分，不调用视觉 API")
    intent = parser.add_mutually_exclusive_group()
    intent.add_argument("--request",type=Path)
    intent.add_argument("--query",help="中文选片需求")
    intent.add_argument("--interactive",action="store_true",help="在终端输入一次需求")
    parser.add_argument("--parse-only",action="store_true",help="仅解析需求并保存任务")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--only",action="store_true",help="只执行自适应选片，不做基线对比")
    args = parser.parse_args()
    natural = args.interactive or args.query is not None
    if args.parse_only and not natural:
        parser.error("--parse-only 需要 --query 或 --interactive")
    args.mode = args.mode or ("vision" if natural else "local")
    if natural and args.mode not in ("fusion","vision"):
        parser.error("自然语言请使用 fusion 或 vision 模式")
    if not args.parse_only and not (args.assessments or args.photos):
        parser.error("请提供 --assessments 或 --photos")
    if not args.parse_only and args.mode != "local" and not args.assessments:
        parser.error("请通过 --assessments 提供已有视觉分析")
    default_dir = {"local":"selection_v2","text":"selection_v21"}.get(args.mode,"selection_v22_"+args.mode)
    if natural:
        default_dir = "selection_v23_preview" if args.parse_only else "selection_v23"
    out = (args.out or ROOT/"outputs"/default_dir).resolve()
    if not out.is_relative_to((ROOT/"outputs").resolve()):
        parser.error("输出目录必须位于 outputs 下")
    targets = {"results.json","summary.csv","details.csv","comparison.jpg","text_reviews.json"}
    if natural:
        targets.update({"request.json","parse.json"})
    request_file = request_path(args.request) if not natural else None
    if any(p and p.resolve() in {out/name for name in targets} for p in (request_file,args.assessments)):
        parser.error("输出文件不能覆盖输入")
    try:
        if natural:
            from src.modules.request_parser import parse_request
            query = input("请输入选片需求：") if args.interactive else args.query
            print("正在解析需求……", flush=True)
            request, usage = parse_request(query)
            write_json(out/"request.json", request)
            write_json(out/"parse.json", dict(query=query, mode=args.mode, api_usage=usage))
            print(json.dumps(request, ensure_ascii=False, indent=2))
            print("解析用量", usage, "任务文件", out/"request.json", flush=True)
            if args.parse_only:
                return 0
        else:
            request = load(request_file)
        task = LocalSelection(get_rows(args), request, reasoning_mode=args.mode)
        methods = ["adaptive"] if args.only else ["random","top_k","fixed_g","adaptive"]
        results = {}
        for method in methods:
            start = perf_counter()
            r = task.run(method, diagnostics=not args.only)
            r["seconds"] = round(perf_counter()-start,4)
            results[method] = r
            print(method, r["status"], *[p["image_path"] for p in r["selected"]], flush=True)
            if r["unmet_constraints"]:
                print("；".join(r["unmet_constraints"]))
        export(out,results)
        if args.mode != "local":
            print("共享用量:", task.usage, flush=True)
            write_json(out/"text_reviews.json", {"api_usage": task.usage,
                       "reviews": list(task.reviews.values()), "style_scores": task.style_scores})
        print("输出目录:",out)
        return int(any(not r["constraints_satisfied"] for r in results.values()))
    except EOFError:
        parser.error("没有读到输入，请使用 --query 传入需求")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
