"""Run `python main.py` for the GUI, or add --cli for a terminal game."""

import argparse
import math


def main():
    parser = argparse.ArgumentParser(description="本地五子棋：可配置棋盘与连珠数，支持三种对战模式")
    parser.add_argument("--cli", action="store_true", help="使用命令行界面")
    parser.add_argument("--board", type=int, default=15, help="棋盘边长（默认 15）")
    parser.add_argument("--win", type=int, default=5, help="获胜连珠数（默认 5）")
    parser.add_argument("--mode", choices=("pvp", "pva", "ava"), default="pva", help="人人 / 人机 / 机机")
    parser.add_argument("--human", choices=("black", "white"), default="black", help="人机模式中玩家的棋色")
    parser.add_argument("--time", type=float, default=1.0, help="AI 每步时限，秒（默认 1，作业评测通常为 5）")
    parser.add_argument("--ai-black", help="黑棋 AI 文件路径（命令行模式）")
    parser.add_argument("--ai-white", help="白棋 AI 文件路径（命令行模式）")
    parser.add_argument("--quiet", action="store_true", help="命令行机机对战仅显示最终棋盘和结果")
    args = parser.parse_args()
    if not 3 <= args.win <= args.board:
        parser.error("必须满足：3 ≤ 连珠数 ≤ 棋盘边长")
    if not math.isfinite(args.time) or args.time <= 0:
        parser.error("每步时限必须是有限的正数")
    if args.cli:
        from main_cli import run
        return run(args)
    if args.ai_black or args.ai_white:
        parser.error("加载外部 AI 文件请使用 --cli")
    from gui import run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
