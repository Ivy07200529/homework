"""Run from project with python -m src.compose inputs.json --out outputs/post."""
import argparse
import json
from pathlib import Path

from src import ROOT
from src.modules.caption import MAX_CHARS, plan_caption, short_caption, validate_caption
from src.modules.layout import render_post


def compose(payload, output_dir, *, base_dir=".", font_path=None, layout="grid",
            fit="cover", caption=None):
    """Join selected text and local paths by ID. Only render_post accesses pixels."""
    if isinstance(payload, list):
        if any(not row.get("image_id") or row.get("status") == "error" for row in payload):
            raise ValueError("评分列表包含失败项，请检查图片或明确传入 selected_images")
        payload = {"selected_images": [row["image_id"] for row in payload],
                   "aesthetic_results": payload}
    order = payload["selected_images"]
    if not isinstance(order, list) or any(not isinstance(i, str) or not i.strip() for i in order):
        raise ValueError("selected_images 应为有序的照片 ID 列表")
    if layout == "grid" and len(order) != 9:
        raise ValueError(f"九宫格需要恰好 9 张照片，收到 {len(order)} 张。其他张数可用 --layout flow")
    photos = {r["image_id"]: r for r in payload["aesthetic_results"]
              if r.get("image_id") and r.get("status") != "error"}
    missing = [i for i in order if not photos.get(i, {}).get("image_path")]
    if missing:
        raise ValueError(f"缺少入选照片的本地路径 {missing}")
    texts = {i: payload.get("text_by_id", {}).get(i, photos[i]) for i in order}
    plan = plan_caption(order, texts, preferred_terms=payload.get("preferred_terms", []))
    if caption is not None:
        draft = {"caption": caption, "evidence": order}
    elif "draft" in payload:
        draft = payload["draft"]
    elif plan["missing_ids"]:
        raise ValueError("入选照片缺少文字。请提供 text_by_id 或使用 --caption 手写短句")
    else:
        draft = short_caption(plan)
    validate_caption(draft, plan, max_chars=payload.get("caption_limit", MAX_CHARS))
    paths = [Path(base_dir) / photos[i]["image_path"] for i in plan["display_order"]]
    boxes = render_post(paths, draft["caption"], output_dir, font_path=font_path,
                        layout=layout, fit=fit,
                        preserve={p for p,uid in zip(paths,plan["display_order"])
                                  if uid in payload.get("preserve_frame",[])})
    return {"layout": dict(zip(order, boxes)), **draft}


def main():
    parser = argparse.ArgumentParser(description="PhotoCurator 九宫格排版与短文案")
    parser.add_argument("input", type=Path, help="选片、逐图文字和本地路径 JSON")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "post")
    parser.add_argument("--layout", choices=("grid", "flow"), default="grid",
                        help="grid 排九宫格，flow 按原图比例自动分行")
    parser.add_argument("--fit", choices=("cover", "contain"), default="cover",
                        help="九宫格默认居中裁方，contain 保留完整画面并留边")
    parser.add_argument("--caption", help="手写短句，可配合仅有评分的结果使用")
    parser.add_argument("--font", type=Path, help="可选的中文字体文件")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        # src.assess writes paths relative to project. Custom manifests use their own folder.
        base = ROOT if isinstance(payload, list) else args.input.parent
        compose(payload, args.out, base_dir=base, font_path=args.font,
                layout=args.layout, fit=args.fit, caption=args.caption)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"已导出到 {args.out}  (post.png, collage.png, caption.txt)")
    if args.layout == "grid":
        print("九张单图按发布顺序保存在 tiles/01.jpg 至 tiles/09.jpg")


if __name__ == "__main__":
    main()
