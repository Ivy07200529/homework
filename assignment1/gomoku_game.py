"""Generalized Gomoku rules. Coordinates are zero-based (row, column)."""

from dataclasses import dataclass, field

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def validate_config(board_size, win_length):
    if not isinstance(board_size, int) or not isinstance(win_length, int):
        raise ValueError("棋盘大小和连珠数必须为整数")
    if board_size < 3 or not 3 <= win_length <= board_size:
        raise ValueError("参数必须满足：棋盘大小 ≥ 3，3 ≤ 连珠数 ≤ 棋盘大小")


def winning_line(board, row, col, player, win_length):
    n = len(board)
    for dr, dc in DIRECTIONS:
        line = [(row, col)]
        for sign in (-1, 1):
            r, c = row + dr * sign, col + dc * sign
            while 0 <= r < n and 0 <= c < n and board[r][c] == player:
                line.append((r, c))
                r, c = r + dr * sign, c + dc * sign
        if len(line) >= win_length:
            return sorted(line)
    return []


@dataclass
class GomokuGame:
    board_size: int = 15
    win_length: int = 5
    board: list = field(init=False)
    current_player: int = field(default=1, init=False)
    winner: int = field(default=0, init=False)
    finished: bool = field(default=False, init=False)
    history: list = field(default_factory=list, init=False)
    winning_cells: list = field(default_factory=list, init=False)

    def __post_init__(self):
        validate_config(self.board_size, self.win_length)
        self.board = [[0] * self.board_size for _ in range(self.board_size)]

    def play(self, move):
        if self.finished:
            raise ValueError("本局已结束，请开始新局")
        if not isinstance(move, tuple) or len(move) != 2:
            raise ValueError("落子必须是 (row, col) 元组")
        r, c = move
        if type(r) is not int or type(c) is not int:
            raise ValueError("落子坐标必须为整数")
        if not (0 <= r < self.board_size and 0 <= c < self.board_size):
            raise ValueError("落子坐标超出棋盘")
        if self.board[r][c]:
            raise ValueError("这个位置已有棋子")
        player = self.current_player
        self.board[r][c] = player
        self.history.append((r, c, player))
        self.winning_cells = winning_line(self.board, r, c, player, self.win_length)
        if self.winning_cells:
            self.winner, self.finished = player, True
        elif len(self.history) == self.board_size ** 2:
            self.finished = True
        else:
            self.current_player = 3 - player

    def undo(self, count=1):
        for _ in range(min(count, len(self.history))):
            r, c, player = self.history.pop()
            self.board[r][c] = 0
            self.current_player = player
        self.winner, self.finished, self.winning_cells = 0, False, []

    def last_move_of(self, player):
        for r, c, color in reversed(self.history):
            if color == player:
                return r, c
        return None

    def snapshot(self):
        return [row[:] for row in self.board]
