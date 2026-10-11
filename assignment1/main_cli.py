"""Command-line game runner, including AI files using the course protocol."""

import importlib.util
from pathlib import Path
import sys
import threading
import time

from gomoku_ai import GomokuAI
from gomoku_game import GomokuGame


def load_ai(path, player, n, k):
    if not path:
        return GomokuAI(player, n, k)
    source = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"gomoku_player_{player}", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载 AI 文件：{source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.GomokuAI(player, n, k)


def timed_move(ai, board, last_move, seconds):
    result = {}

    def worker():
        try:
            result["move"] = ai.get_move(board, last_move, seconds)
        except BaseException as exc:
            result["error"] = exc

    started = time.perf_counter()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(seconds)
    elapsed = time.perf_counter() - started
    if thread.is_alive():
        raise TimeoutError(f"超过 {seconds:g} 秒时限")
    if "error" in result:
        raise RuntimeError(f"AI 运行异常：{result['error']}") from result["error"]
    return result["move"], elapsed


def print_board(game):
    print("\n    " + " ".join(f"{c:2}" for c in range(game.board_size)))
    for r, row in enumerate(game.board):
        print(f"{r:2}  " + " ".join(f"{'.XO'[cell]:>2}" for cell in row))


def run(args):
    game = GomokuGame(args.board, args.win)
    human = 1 if args.human == "black" else 2
    players = {}
    for color, path in ((1, args.ai_black), (2, args.ai_white)):
        if args.mode == "ava" or (args.mode == "pva" and color != human):
            try:
                players[color] = load_ai(path, color, args.board, args.win)
            except Exception as exc:
                print(f"无法初始化 AI：{exc}")
                return 1
    print(f"{args.board}×{args.board} 棋盘，{args.win} 连胜。X=黑棋，O=白棋。")
    print("坐标从 0 开始。输入 行 列 落子；u 悔棋；q 退出。")
    while not game.finished:
        if not args.quiet:
            print_board(game)
        player = game.current_player
        label = "黑棋" if player == 1 else "白棋"
        if player in players:
            try:
                move, elapsed = timed_move(players[player], game.snapshot(),
                    game.last_move_of(3 - player), args.time)
                game.play(move)
            except Exception as exc:
                print(f"{label} AI 判负：{exc}")
                return 1
            if not args.quiet:
                print(f"{label} AI → {move}，耗时 {elapsed:.3f} 秒")
        else:
            try:
                raw = input(f"{label}落子 > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出")
                return 0
            if raw == "q":
                return 0
            if raw == "u":
                game.undo(2 if args.mode == "pva" else 1)
                continue
            try:
                parts = raw.replace(",", " ").split()
                if len(parts) != 2:
                    raise ValueError("请输入两个整数，例如：7 7")
                game.play(tuple(map(int, parts)))
            except ValueError as exc:
                print(exc)
    print_board(game)
    print(("黑棋获胜！" if game.winner == 1 else "白棋获胜！") if game.winner else "和棋！")
    print(f"本局共 {len(game.history)} 手")
    return 0
