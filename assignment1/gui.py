"""Tkinter desktop interface. AI searches run outside the UI thread."""

import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gomoku_ai import ENGINE_VERSION, GomokuAI
from gomoku_game import GomokuGame
from main_cli import timed_move
from random_ai import GomokuAI as RandomAI

BG = "#172b29"
PANEL = "#203b37"
TEXT = "#f5f1e7"
MUTED = "#adc2b8"
ACCENT = "#d9b978"
BOARD = "#e8cc96"
GRID = "#97794e"
MODES = {"人机对战": "pva", "人人对战": "pvp", "机机对战": "ava"}
AI_PAIRS = {
    "搜索 AI 对搜索 AI": (GomokuAI, GomokuAI),
    "搜索 AI 对随机 AI": (GomokuAI, RandomAI),
}


class GomokuApp:
    def __init__(self, root, args):
        self.root = root
        self.root.title("五子棋 · Local Gomoku")
        self.root.geometry("1060x790")
        self.root.minsize(860, 650)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.messages = queue.Queue()
        self.generation = 0
        self.cancel_event = threading.Event()
        self.busy = False
        self.game = None
        self.hover = None
        self.mode_var = tk.StringVar(value=next(label for label, mode in MODES.items() if mode == args.mode))
        self.size_var = tk.StringVar(value=str(args.board))
        self.win_var = tk.StringVar(value=str(args.win))
        self.time_var = tk.StringVar(value=str(args.time))
        self.human_var = tk.StringVar(value="黑棋 · 先手" if args.human == "black" else "白棋 · 后手")
        self.opponent_var = tk.StringVar(value=next(iter(AI_PAIRS)))
        self.status_var = tk.StringVar(value="")
        self.detail_var = tk.StringVar(value="")
        self.stats_var = tk.StringVar(value="点击棋盘交叉点落子")
        self._build()
        self.new_game()
        self.root.after(40, self.poll)

    def _label(self, parent, text=None, variable=None, size=11, color=TEXT, **kwargs):
        return tk.Label(parent, text=text, textvariable=variable,
                        bg=parent.cget("bg"), fg=color,
                        font=("Microsoft YaHei UI", size), **kwargs)

    def _build(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", padding=5, font=("Microsoft YaHei UI", 10))
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=30, pady=(22, 16))
        self._label(header, "五子棋", size=25).pack(side="left")
        self._label(header, f"LOCAL GOMOKU  /  离线搜索 AI {ENGINE_VERSION}", size=10, color=MUTED).pack(side="left", padx=20, pady=(12, 0))
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        sidebar = tk.Frame(body, bg=PANEL, width=270)
        sidebar.pack(side="right", fill="y", padx=(20, 0))
        sidebar.pack_propagate(False)
        state = tk.Frame(sidebar, bg=PANEL)
        state.pack(side="bottom", fill="x", padx=20, pady=(12, 18))
        tk.Frame(state, bg="#416055", height=1).pack(fill="x", pady=(0, 12))
        self._label(state, variable=self.status_var, size=17, anchor="w").pack(fill="x")
        self._label(state, variable=self.detail_var, size=10, color=MUTED, anchor="w").pack(fill="x", pady=(5, 8))
        self._label(state, variable=self.stats_var, size=10, color=MUTED,
                    wraplength=225, justify="left", anchor="w", height=4).pack(fill="x")
        actions = tk.Frame(sidebar, bg=PANEL)
        actions.pack(side="bottom", fill="x", padx=20)
        tk.Button(actions, text="开始新局", command=self.new_game, bg=ACCENT,
                  fg=BG, activebackground="#edcf95", relief="flat", cursor="hand2",
                  font=("Microsoft YaHei UI", 12, "bold")).pack(fill="x", ipady=5, pady=(7, 8))
        action_row = tk.Frame(actions, bg=PANEL)
        action_row.pack(fill="x")
        self.undo_button = tk.Button(action_row, text="悔棋", command=self.undo,
                  bg="#34544b", fg=TEXT, disabledforeground="#82998f", relief="flat",
                  activebackground="#456b5e", cursor="hand2", font=("Microsoft YaHei UI", 10))
        self.undo_button.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 6))
        tk.Button(action_row, text="导出棋谱", command=self.export_game,
                  bg="#34544b", fg=TEXT, relief="flat", activebackground="#456b5e",
                  cursor="hand2", font=("Microsoft YaHei UI", 10)).pack(
                      side="left", fill="x", expand=True, ipady=3)
        self._label(actions, "设置将在开始新局时生效", size=9, color=MUTED).pack(pady=(7, 0))
        settings_area = tk.Frame(sidebar, bg=PANEL)
        settings_area.pack(fill="both", expand=True, padx=(20, 6), pady=(16, 0))
        settings_canvas = tk.Canvas(settings_area, bg=PANEL, highlightthickness=0, width=225)
        scrollbar = ttk.Scrollbar(settings_area, orient="vertical", command=settings_canvas.yview)
        scrollbar.pack(side="right", fill="y")
        settings_canvas.pack(side="left", fill="both", expand=True)
        settings_canvas.configure(yscrollcommand=scrollbar.set)
        settings = tk.Frame(settings_canvas, bg=PANEL)
        settings_window = settings_canvas.create_window((0, 0), window=settings, anchor="nw")
        settings.bind("<Configure>", lambda event: settings_canvas.configure(scrollregion=settings_canvas.bbox("all")))
        settings_canvas.bind("<Configure>", lambda event: settings_canvas.itemconfigure(settings_window, width=event.width))

        def scroll_settings(event):
            if str(event.widget).startswith(str(settings_area)) and settings_canvas.yview() != (0.0, 1.0):
                settings_canvas.yview_scroll(-int(event.delta / 120), "units")

        self.root.bind("<MouseWheel>", scroll_settings)
        self._label(settings, "对局设置", size=15).pack(anchor="w", pady=(0, 12))
        self._combo(settings, "对战模式", self.mode_var, list(MODES))
        row = tk.Frame(settings, bg=PANEL)
        row.pack(fill="x", pady=(0, 9))
        for title, variable in (("棋盘边长 N", self.size_var), ("连珠数 K", self.win_var)):
            cell = tk.Frame(row, bg=PANEL)
            cell.pack(side="left", fill="x", expand=True)
            self._label(cell, title, size=10, color=MUTED).pack(anchor="w", pady=(0, 5))
            tk.Spinbox(cell, from_=3, to=25, width=7, textvariable=variable,
                       font=("Microsoft YaHei UI", 11), relief="flat").pack(anchor="w", ipady=4)
        human_setting = self._combo(settings, "玩家执子 · 人机模式", self.human_var, ["黑棋 · 先手", "白棋 · 后手"])
        time_setting = self._combo(settings, "每步思考上限 / 秒", self.time_var, ["0.2", "0.5", "1.0", "2.0", "5.0"], readonly=False)
        opponent_setting = self._combo(settings, "AI 组合 · 机机模式", self.opponent_var,
                                      list(AI_PAIRS))

        def update_settings(*unused):
            for setting in (human_setting, time_setting, opponent_setting):
                setting.pack_forget()
            mode = MODES[self.mode_var.get()]
            if mode == "pva":
                human_setting.pack(fill="x")
            if mode != "pvp":
                time_setting.pack(fill="x")
            if mode == "ava":
                opponent_setting.pack(fill="x")

        self.mode_var.trace_add("write", update_settings)
        update_settings()
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(left, bg=BOARD, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<Leave>", self.leave)
        self._label(left, "空心标记为上一手  ·  金色圆环为获胜连线", size=9, color=MUTED).pack(anchor="w", pady=(10, 0))

    def _combo(self, parent, label, variable, values, readonly=True):
        group = tk.Frame(parent, bg=parent.cget("bg"))
        group.pack(fill="x")
        self._label(group, label, size=10, color=MUTED).pack(anchor="w", pady=(0, 5))
        ttk.Combobox(group, textvariable=variable, values=values,
                     state="readonly" if readonly else "normal").pack(fill="x", pady=(0, 10))
        return group

    def new_game(self):
        try:
            n, k, seconds = int(self.size_var.get()), int(self.win_var.get()), float(self.time_var.get())
            if not 3 <= n <= 25 or not 3 <= k <= n:
                raise ValueError("图形界面支持 3–25 路棋盘，连珠数须在 3 和棋盘边长之间。")
            if not 0.02 <= seconds <= 60:
                raise ValueError("思考上限须在 0.02–60 秒之间。")
            game = GomokuGame(n, k)
        except ValueError as exc:
            messagebox.showerror("请检查设置", str(exc), parent=self.root)
            return
        self.cancel_event.set()
        self.cancel_event = threading.Event()
        self.generation += 1
        self.busy, self.hover = False, None
        self.game, self.seconds = game, seconds
        self.mode = MODES[self.mode_var.get()]
        self.human = 1 if self.human_var.get().startswith("黑") else 2
        self.players = {}
        self.player_names = {1: "玩家", 2: "玩家"}
        pair = AI_PAIRS[self.opponent_var.get()]
        for player in (1, 2):
            if self.mode == "ava" or (self.mode == "pva" and player != self.human):
                cls = pair[player - 1] if self.mode == "ava" else GomokuAI
                ai = cls(player, n, k)
                self.player_names[player] = {GomokuAI: "我的 AI", QtyAI: "qty", RandomAI: "随机 AI"}[cls]
                if isinstance(ai, GomokuAI):
                    ai.cancel_event = self.cancel_event
                self.players[player] = ai
        self.stats_var.set("点击棋盘交叉点落子" if self.mode != "ava" else "AI 自动对战中")
        self.refresh()
        self.root.after(100, self.maybe_ai)

    def geometry(self):
        width, height = max(self.canvas.winfo_width(), 100), max(self.canvas.winfo_height(), 100)
        edge = min(width, height) - 70
        return (width - edge) / 2, (height - edge) / 2, edge / (self.game.board_size - 1)

    def draw(self):
        self.canvas.delete("all")
        if self.game is None:
            return
        n = self.game.board_size
        x0, y0, step = self.geometry()
        end = step * (n - 1)
        for i in range(n):
            x, y = x0 + step * i, y0 + step * i
            self.canvas.create_line(x, y0, x, y0 + end, fill=GRID)
            self.canvas.create_line(x0, y, x0 + end, y, fill=GRID)
            self.canvas.create_text(x, y0 - 20, text=chr(65 + i), fill="#765d3d", font=("Segoe UI", 9))
            self.canvas.create_text(x0 - 22, y, text=str(i + 1), fill="#765d3d", font=("Segoe UI", 9))
        if n >= 9 and n % 2:
            marks = (3, n // 2, n - 4) if n >= 13 else (2, n // 2, n - 3)
            for r, c in ((marks[0], marks[0]), (marks[0], marks[2]),
                         (marks[1], marks[1]), (marks[2], marks[0]), (marks[2], marks[2])):
                x, y = x0 + c * step, y0 + r * step
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=GRID, outline="")
        radius = step * 0.42
        for r, row in enumerate(self.game.board):
            for c, stone in enumerate(row):
                if not stone:
                    continue
                x, y = x0 + c * step, y0 + r * step
                self.canvas.create_oval(x - radius + 2, y - radius + 3, x + radius + 2, y + radius + 3,
                                        fill="#b1976c", outline="")
                self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                        fill="#25312e" if stone == 1 else "#fffaf0",
                                        outline="#101c18" if stone == 1 else "#c9bda3", width=1.5)
                self.canvas.create_oval(x - radius * .5, y - radius * .55,
                                        x - radius * .05, y - radius * .1,
                                        fill="#45514b" if stone == 1 else "#ffffff", outline="")
        if self.game.history:
            r, c, stone = self.game.history[-1]
            x, y = x0 + c * step, y0 + r * step
            mark = max(3, step * .09)
            self.canvas.create_oval(x - mark, y - mark, x + mark, y + mark,
                                    outline="#d8b66a" if stone == 1 else "#927034", width=2)
        for r, c in self.game.winning_cells:
            x, y = x0 + c * step, y0 + r * step
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                    outline="#bc7429", width=3)
        if self.hover is not None and not self.busy and not self.game.finished:
            r, c = self.hover
            if not self.game.board[r][c] and self.game.current_player not in self.players:
                x, y = x0 + c * step, y0 + r * step
                self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                        outline="#4e6b55", width=2, dash=(3, 3))

    def event_cell(self, event):
        if self.game is None:
            return None
        x0, y0, step = self.geometry()
        c, r = round((event.x - x0) / step), round((event.y - y0) / step)
        if 0 <= r < self.game.board_size and 0 <= c < self.game.board_size:
            if abs(event.x - x0 - c * step) <= step * .48 and abs(event.y - y0 - r * step) <= step * .48:
                return r, c
        return None

    def motion(self, event):
        cell = self.event_cell(event)
        if cell != self.hover:
            self.hover = cell
            self.draw()

    def leave(self, event):
        self.hover = None
        self.draw()

    def click(self, event):
        if self.game is None or self.game.finished or self.busy or self.game.current_player in self.players:
            return
        cell = self.event_cell(event)
        if cell is None:
            return
        try:
            self.game.play(cell)
        except ValueError as exc:
            self.stats_var.set(str(exc))
            return
        self.stats_var.set(f"上一手：{chr(65 + cell[1])}{cell[0] + 1}")
        self.refresh()
        self.root.after(60, self.maybe_ai)

    def refresh(self):
        if self.game.finished:
            self.status_var.set("黑棋获胜" if self.game.winner == 1 else "白棋获胜" if self.game.winner == 2 else "本局和棋")
        else:
            color = "黑棋" if self.game.current_player == 1 else "白棋"
            self.status_var.set(color + (" · 思考中…" if self.busy else " · 请落子"))
        detail = f"{self.game.board_size} × {self.game.board_size}  /  {self.game.win_length} 连胜  /  第 {len(self.game.history)} 手"
        if self.mode == "ava":
            detail += f"\n黑：{self.player_names[1]} · 白：{self.player_names[2]}"
        self.detail_var.set(detail)
        self.undo_button.configure(state="normal" if self.game.history and not self.busy and self.mode != "ava" else "disabled")
        self.draw()

    def maybe_ai(self):
        if self.game is None or self.busy or self.game.finished or self.game.current_player not in self.players:
            return
        player = self.game.current_player
        ai = self.players[player]
        generation = self.generation
        board = self.game.snapshot()
        previous = self.game.last_move_of(3 - player)
        seconds = self.seconds
        self.busy = True
        self.refresh()

        def worker():
            try:
                move, elapsed = timed_move(ai, board, previous, seconds)
                stats = getattr(ai, "last_stats", getattr(ai, "stats", {}))
                self.messages.put((generation, move, elapsed, stats, None))
            except Exception as exc:
                self.messages.put((generation, None, 0, {}, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                generation, move, elapsed, stats, error = self.messages.get_nowait()
                if generation != self.generation:
                    continue
                self.busy = False
                if error is None:
                    try:
                        self.game.play(move)
                    except ValueError as exc:
                        error = str(exc)
                if error:
                    self.game.winner = 3 - self.game.current_player
                    self.game.finished = True
                    self.stats_var.set(f"AI 判负：{error}")
                else:
                    self.stats_var.set(self.format_ai_status(move, elapsed, stats))
                self.refresh()
                self.root.after(260, self.maybe_ai)
        except queue.Empty:
            pass
        self.root.after(40, self.poll)

    @staticmethod
    def format_ai_status(move, elapsed, stats):
        first = f"AI 落子 {chr(65 + move[1])}{move[0] + 1} · {elapsed:.2f} 秒"
        tactic = stats.get("tactic")
        if tactic == "unavoidable_double_threat":
            points = " / ".join(chr(65 + c) + str(r + 1)
                                for r, c in stats["opponent_winning_points"])
            detail = f"落子前双杀：{points}\n已封住一个，仍有获胜点"
        elif tactic == "forced_loss":
            detail = "已确认对手有连续强制杀棋\n继续行棋，等待对方失误"
        elif tactic == "forcing_win":
            detail = "已验证连续强制获胜路线"
        elif tactic == "forced_block":
            detail = "封住对手的一步获胜点"
        elif tactic == "win_now":
            detail = "直接连珠获胜"
        else:
            depth = stats.get("completed_depth", stats.get("depth", 0))
            detail = f"完成深度 {depth} · 搜索 {stats.get('nodes', 0):,} 个节点"
        return first + "\n" + detail

    def export_game(self):
        if self.game is None:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="导出当前棋谱",
            initialdir=str(Path(__file__).resolve().parent),
            initialfile=f"gomoku_{self.game.board_size}x{self.game.board_size}_{len(self.game.history)}moves.json",
            defaultextension=".json", filetypes=[("JSON 棋谱", "*.json")])
        if not path:
            return
        record = {
            "format": "local-gomoku-record-v1", "engine_version": ENGINE_VERSION,
            "board_size": self.game.board_size, "win_length": self.game.win_length,
            "mode": self.mode, "time_limit": self.seconds,
            "current_player": self.game.current_player, "finished": self.game.finished,
            "winner": self.game.winner, "board": self.game.snapshot(),
            "players": dict(self.player_names),
            "moves": [{"player": player, "row": r, "col": c,
                       "label": chr(65 + c) + str(r + 1)} for r, c, player in self.game.history],
        }
        try:
            Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc), parent=self.root)
            return
        self.stats_var.set(f"棋谱已保存\n{Path(path).name}")

    def undo(self):
        if self.busy or not self.game.history or self.mode == "ava":
            return
        count = 1
        if self.mode == "pva":
            # Rewind to just before the player's last move, including an AI reply.
            count = 0
            for _, _, player in reversed(self.game.history):
                count += 1
                if player == self.human:
                    break
            else:
                return
        self.game.undo(count)
        self.stats_var.set("已悔棋，请重新落子")
        self.refresh()

    def close(self):
        self.cancel_event.set()
        self.root.destroy()


def run(args):
    root = tk.Tk()
    GomokuApp(root, args)
    root.mainloop()
    return 0
