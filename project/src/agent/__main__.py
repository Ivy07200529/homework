"""Run with python -m src.agent --help."""

import argparse
import json
from pathlib import Path

from src.agent.workflow import run_agent


def main():
    parser = argparse.ArgumentParser(description="PhotoCurator 对话式选片、配文与排版")
    parser.add_argument("query", nargs="?", help="中文要求，省略时进入连续对话")
    parser.add_argument("--session", default="default", help="会话名，默认 default")
    parser.add_argument("--photos", type=Path, help="照片目录，默认项目 photos/")
    parser.add_argument("--offline", action="store_true", help="只使用本地规则、缓存和模型")
    parser.add_argument("--preview", action="store_true", help="只解析计划，复杂需求仍可能调用文字 API")
    parser.add_argument("--new", action="store_true", help="本次从空白上下文开始")
    args = parser.parse_args()
    fresh = args.new
    if args.query is None:
        print(
            "输入选片要求，例如「选4张竖图」。后续可说「换掉第二张」「文案改得更轻松」「结果在哪里」。输入 /exit 退出。"
        )
    while True:
        try:
            query = args.query if args.query is not None else input("你 > ").strip()
            if query in ("/exit", "退出"):
                return 0
            if query == "/new":
                fresh = True
                print("下一条需求将开启新任务。")
                continue
            report = run_agent(
                query,
                session=args.session,
                photos=args.photos,
                offline=args.offline,
                preview=args.preview,
                fresh=fresh,
                progress=lambda message: print(message, flush=True),
            )
            print(" → ".join(f"{step['node']} {step['seconds']}s" for step in report["trace"]))
            if report["status"] == "preview":
                print(json.dumps(report["job"], indent=2, ensure_ascii=False))
            if report["status"] in ("ok", "clarify", "blocked"):
                fresh = False
            if report["status"] == "ok":
                for pos, row in enumerate(report["ordered"], 1):
                    group = report["groups"].get(row["image_id"])
                    label = f"[{group}] " if group else ""
                    print(
                        f"{pos}. {label}{Path(row['image_path']).name}  AP {row['aesthetic_score']:.2f}"
                    )
                if report["caption"]:
                    print(f"配文 [{report['caption']['source']}] {report['caption']['caption']}")
            for note in report["notes"]:
                print(note)
            print(report["message"] or report["out"])
            if args.query is not None:
                return int(report["status"] in ("blocked", "clarify"))
        except (EOFError, KeyboardInterrupt):
            return 0
        except (OSError, ValueError) as exc:
            print(exc)
            if args.query is not None:
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
