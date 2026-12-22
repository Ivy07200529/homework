"""Command-line interface for local assessment and optional vision analysis."""
import argparse
from pathlib import Path

from src import ROOT
from src.modules.assessment import assess_photos, write_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description="PhotoCurator 批量审美评分与视觉理解")
    parser.add_argument("paths", nargs="+", type=Path, help="图片或目录，可同时传多个")
    parser.add_argument("--vision", action="store_true", help="向配置的 API 发送图片缩略图并生成短评")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "assessments.json",
                        help="结果文件，默认 outputs/assessments.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".json" or not output.is_relative_to((ROOT / "outputs").resolve()):
        parser.error("结果文件须为本项目 outputs 目录下的 .json 文件")
    images = []
    for path in args.paths:
        if path.is_dir():
            images.extend(sorted(p for p in path.rglob("*")
                                 if p.is_file() and p.suffix.lower() in EXTENSIONS))
        else:
            images.append(path)
    if not images:
        parser.error("目录中没有支持的照片")
    results = []
    if args.vision:
        from src.modules.vision_batch import analyze_batch
        prepared,report=analyze_batch(images,progress=print)
        write_json(output.with_suffix(".vision.json"),report)
    for index, path in enumerate(images, 1):
        print(f"[{index}/{len(images)}] {path}", flush=True)
        result = prepared[index-1] if args.vision else assess_photos([path])[0]
        results.append(result)
        print(result["status"], result["aesthetic_score"], result["error"] or "", flush=True)
    write_json(output, results)
    print(f"{len(results)} 张照片，结果已保存到 {output}")
    return int(any(r["status"] in ("error", "partial") for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
