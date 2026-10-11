"""Offline Gomoku AI: threat-aware alpha-beta minimax and iterative deepening.

Standalone course protocol implementation; uses only the Python standard library.
"""

import random
import time

NAME = "Adaptive Fast Minimax"
ENGINE_VERSION = "2.2-fast.1"


class _SearchTimeout(Exception):
    pass


class _TacticalTimeout(Exception):
    pass


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        if player_id not in (1, 2) or not 3 <= win_length <= board_size:
            raise ValueError("Invalid player, board size or win length")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.max_depth = 10
        self.cancel_event = None
        self.last_stats = {}
        n, k = board_size, win_length
        self.windows = []
        self.memberships = [[] for _ in range(n * n)]
        for r in range(n):
            for c in range(n):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    if 0 <= r + (k - 1) * dr < n and 0 <= c + (k - 1) * dc < n:
                        cells = tuple((r + i * dr) * n + c + i * dc for i in range(k))
                        index = len(self.windows)
                        self.windows.append(cells)
                        for cell in cells:
                            self.memberships[cell].append(index)
        self.window_masks = [sum(1 << cell for cell in cells) for cells in self.windows]
        # Whole lines are used to distinguish usable open runs from blocked or
        # broken shapes. Each move changes at most four of these lines.
        self.lines = []
        self.cell_lines = [[] for _ in range(n * n)]
        starts = [(r, 0, 0, 1) for r in range(n)] + [(0, c, 1, 0) for c in range(n)]
        starts += [(0, c, 1, 1) for c in range(n)] + [(r, 0, 1, 1) for r in range(1, n)]
        starts += [(0, c, 1, -1) for c in range(n)] + [(r, n - 1, 1, -1) for r in range(1, n)]
        for r, c, dr, dc in starts:
            line = []
            while 0 <= r < n and 0 <= c < n:
                line.append(r * n + c)
                r, c = r + dr, c + dc
            if len(line) >= k:
                index = len(self.lines)
                self.lines.append(tuple(line))
                for cell in line:
                    self.cell_lines[cell].append(index)
        self.neighbors = []
        self.center = []
        for r in range(n):
            for c in range(n):
                self.neighbors.append(tuple(rr * n + cc
                    for rr in range(max(0, r - 2), min(n, r + 3))
                    for cc in range(max(0, c - 2), min(n, c + 3))
                    if (rr, cc) != (r, c)))
                self.center.append(-abs(2 * r - n + 1) - abs(2 * c - n + 1))
        self.weights = [0] + [12 ** (i - 1) for i in range(1, k + 1)]
        # A proven win must dominate the sum of all nonterminal window scores.
        self.mate = self.weights[k] * (len(self.windows) + 1) * 100
        rng = random.Random(20260929 + n * 31 + k)
        self.zobrist = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(n * n)]

    def get_move(self, board, last_opponent_move, time_limit):
        start = time.perf_counter()
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("Board dimensions do not match board_size")
        self.cells = [cell for row in board for cell in row]
        if any(cell not in (0, 1, 2) for cell in self.cells):
            raise ValueError("Board cells must be 0, 1 or 2")
        empty = [i for i, cell in enumerate(self.cells) if cell == 0]
        if not empty:
            raise ValueError("No legal moves on a full board")
        best = max(empty, key=lambda i: self.center[i])
        self.nodes = 0
        self.forcing_nodes = 0
        self.tactical_info = {}
        self.root_candidates = None
        completed_depth = 0
        duration = max(0.0, float(time_limit))
        self.deadline = start + max(0.0, duration - max(0.01, duration * 0.08))
        if len(empty) == n * n or duration <= 0.015:
            self.last_stats = {"version": ENGINE_VERSION, "depth": 0, "nodes": 0,
                               "forcing_nodes": 0, "seconds": time.perf_counter() - start}
            return divmod(best, n)
        self.counts = [[0, 0, 0] for _ in self.windows]
        self.near = [0] * (n * n)
        self.key = 0
        self.occupied = 0
        self.empty_count = len(empty)
        self.table = {}
        self.threat_cache = {}
        self.forcing_cache = {}
        self.win_refs = [{}, {}, {}]
        self.follow_refs = [{}, {}, {}]
        self.shape_cache = {}
        self.shape_stack = []
        self.root_fallback = best
        self.total = 0
        try:
            for i, cell in enumerate(self.cells):
                self._check_time()
                if cell:
                    self.occupied |= 1 << i
                    self.key ^= self.zobrist[i][cell - 1]
                    for w in self.memberships[i]:
                        self.counts[w][cell] += 1
                    for neighbor in self.neighbors[i]:
                        self.near[neighbor] += 1
            self.total = sum(self._window_score(count) for count in self.counts)
            for w in range(len(self.windows)):
                if w % 128 == 0:
                    self._check_time()
                self._change_window_threat(w, 1)
            self.line_scores = [self._line_score(line) for line in self.lines]
            self.shape_total = sum(self.line_scores)
            # Scan all K-length windows, so remote wins/blocks are never pruned.
            wins = self._wins(self.player_id)
            if wins:
                best = max(wins, key=lambda i: self.center[i])
                self.tactical_info = {"tactic": "win_now"}
            else:
                threats = self._wins(3 - self.player_id)
                candidates = self._moves(self.player_id, root=True)
                if candidates:
                    best = candidates[0]
                    self.root_fallback = best
                if len(threats) >= 2:
                    # No single move can block two distinct winning squares.
                    self.tactical_info = {
                        "tactic": "unavoidable_double_threat",
                        "opponent_winning_points": tuple(divmod(i, n) for i in sorted(threats)),
                    }
                elif len(threats) == 1:
                    best = next(iter(threats))
                    self.root_fallback = best
                    self.tactical_info = {"tactic": "forced_block"}
                    # Only one square prevents an immediate loss. Return it
                    # without spending time on a diagnosis that cannot change
                    # this move. We deliberately omit the old forced-loss UI hint.
                    self.tactical_info["budget_mode"] = "forced_reply"
                else:
                    # With no K-2 window for either side, shorten quiet-position
                    # thinking. This is a speed/strength tradeoff, not a proof
                    # that a deeper tactical threat cannot exist.
                    quiet = not self.follow_refs[1] and not self.follow_refs[2]
                    if quiet:
                        quiet_seconds = min(.8, duration * .35)
                        self.deadline = min(self.deadline, start + quiet_seconds)
                    self.tactical_info["budget_mode"] = "quiet" if quiet else "tactical"
                    proof = self._try_forcing(self.player_id, 9, duration * .12)
                    if proof:
                        best = proof[0]
                        self.tactical_info = {"tactic": "forcing_win",
                            "forcing_line": tuple(divmod(i, n) for i in proof)}
                    else:
                        self.root_candidates = self._screen_root(candidates, duration * .22)
                        best = self.root_candidates[0]
                        self.root_fallback = best
                        for depth in range(1, self.max_depth + 1):
                            self._check_time()
                            score, move = self._search(depth, -self.mate * 2, self.mate * 2,
                                                       self.player_id, 0, best)
                            if move is not None:
                                best = move
                            completed_depth = depth
                            # A mate-valued score in a selectively pruned tree
                            # is not a global proof. Keep deepening on both wins
                            # and losses; only the verified forcing solver exits
                            # early with a certified sequence.
        except _SearchTimeout:
            if completed_depth == 0:
                best = self.root_fallback
        self.last_stats = {"version": ENGINE_VERSION, "depth": completed_depth, "nodes": self.nodes,
                           "forcing_nodes": self.forcing_nodes,
                           "seconds": time.perf_counter() - start, **self.tactical_info}
        return divmod(best, n)

    def _check_time(self):
        if time.perf_counter() >= self.deadline or (
                self.cancel_event is not None and self.cancel_event.is_set()):
            raise _SearchTimeout

    def _window_score(self, count):
        if count[1] and count[2]:
            return 0
        return self.weights[count[self.player_id]] - self.weights[count[3 - self.player_id]]

    def _wins(self, player):
        return self._threats(player)[0]

    def _change_window_threat(self, w, delta):
        """Maintain reference counts so shared winning squares stay deduplicated."""
        count = self.counts[w]
        if count[1] and count[2]:
            return
        player = 1 if count[1] else 2
        stones = count[player]
        if stones == self.win_length - 1:
            empty = self.window_masks[w] & ~self.occupied
            square = empty.bit_length() - 1
            refs = self.win_refs[player]
            updated = refs.get(square, 0) + delta
            if updated:
                refs[square] = updated
            else:
                del refs[square]
        elif stones == self.win_length - 2:
            empty = self.window_masks[w] & ~self.occupied
            low = empty & -empty
            first, second = low.bit_length() - 1, (empty ^ low).bit_length() - 1
            refs = self.follow_refs[player]
            for move, target in ((first, second), (second, first)):
                targets = refs.setdefault(move, {})
                updated = targets.get(target, 0) + delta
                if updated:
                    targets[target] = updated
                else:
                    del targets[target]
                    if not targets:
                        del refs[move]

    def _line_score(self, line):
        """Score consecutive and one-gap runs within an actually usable segment."""
        values = tuple(self.cells[cell] for cell in line)
        cached = self.shape_cache.get(values)
        if cached is not None:
            return cached
        score = 0
        size, k = len(values), self.win_length
        for player in (1, 2):
            subtotal = 0
            start = 0
            while start < size:
                if values[start] == 3 - player:
                    start += 1
                    continue
                end = start
                while end < size and values[end] != 3 - player:
                    end += 1
                if end - start >= k:
                    runs = []
                    pos = start
                    while pos < end:
                        if values[pos] != player:
                            pos += 1
                            continue
                        first = pos
                        while pos < end and values[pos] == player:
                            pos += 1
                        runs.append((first, pos))
                    for index, (first, last) in enumerate(runs):
                        length = min(last - first, k)
                        opened = int(first > start) + int(last < end)
                        # A segment of exactly K cells cannot make a two-ended
                        # winning threat even if both immediate neighbors are empty.
                        factor = 8 if opened == 2 and end - start > k else 1
                        subtotal += self.weights[length] * factor
                        if index + 1 < len(runs):
                            next_first, next_last = runs[index + 1]
                            combined = last - first + next_last - next_first
                            if next_first == last + 1 and combined < k:
                                opened = int(first > start) + int(next_last < end)
                                factor = 4 if opened == 2 and end - start > k else 1
                                subtotal += self.weights[combined] * factor // 2
                start = end + 1
            score += subtotal if player == self.player_id else -subtotal
        if len(self.shape_cache) < 50000:
            self.shape_cache[values] = score
        return score

    def _threats(self, player):
        """Return immediate wins and move -> distinct next-turn winning squares.

        A K-2 window has exactly two empty cells: playing either one makes the
        other a winning square. Combining overlapping windows detects straight
        and broken open threats, and forks across different directions. Winning
        squares are deduplicated: two windows sharing one square are NOT a fork.
        """
        key = (self.key, player)
        cached = self.threat_cache.get(key)
        if cached is not None:
            return cached
        self._check_time()
        # Copy mutable reference tables: cached parent positions must remain
        # unchanged while descendants temporarily add/remove their threats.
        result = set(self.win_refs[player]), {
            move: set(targets) for move, targets in self.follow_refs[player].items()}
        if len(self.threat_cache) < 20000:
            self.threat_cache[key] = result
        return result

    @staticmethod
    def _forks(continuations):
        return {move for move, targets in continuations.items() if len(targets) >= 2}

    def _evaluate(self):
        """Include usable threats, not just the number of stones in a window."""
        values = {}
        for player in (1, 2):
            wins, continuations = self._threats(player)
            values[player] = (
                len(wins) * self.weights[self.win_length - 1] * 4
                + sum(len(targets) for targets in continuations.values())
                * self.weights[self.win_length - 2] * 2
                + len(self._forks(continuations)) * self.weights[self.win_length - 1] * 8
            )
        return self.total + self.shape_total + values[self.player_id] - values[3 - self.player_id]

    def _moves(self, player, root=False, preferred=None):
        self._check_time()
        if root and self.root_candidates is not None:
            moves = list(self.root_candidates)
            if preferred in moves:
                moves.remove(preferred)
                moves.insert(0, preferred)
            return moves
        wins, attacks = self._threats(player)
        if wins:
            return sorted(wins, key=lambda i: self.center[i], reverse=True)
        blocks, enemy_attacks = self._threats(3 - player)
        if blocks:
            return sorted(blocks, key=lambda i: self.center[i], reverse=True)
        forks = self._forks(attacks)
        if forks:
            return self._rank_moves(player, forks, preferred)
        enemy_forks = self._forks(enemy_attacks)
        if enemy_forks:
            # A defense must occupy a fork's move/target, or force a response
            # with our own four. Check the resulting position, so choosing the
            # far end of a line cannot leave its other winning extension alive.
            candidates = set(enemy_forks) | set(attacks)
            for move in enemy_forks:
                candidates.update(enemy_attacks[move])
            ranked = self._rank_moves(player, candidates, preferred)
            safe = []
            for move in ranked:
                self._check_time()
                self._push(move, player)
                try:
                    our_wins, _ = self._threats(player)
                    their_wins, their_attacks = self._threats(3 - player)
                    # A counter-four only buys a tempo if the blocking move
                    # cannot simultaneously create the opponent's winning fork.
                    dangerous = any(not our_wins or our_wins == {reply}
                                    for reply in self._forks(their_attacks))
                    safe_move = not their_wins and not dangerous
                finally:
                    self._pop(move, player)
                if safe_move:
                    safe.append(move)
                    if root and len(safe) == 1:
                        self.root_fallback = move
            # Keep every safe defense; do not prune them with the quiet-move cap.
            return safe or ranked
        candidates = [i for i, cell in enumerate(self.cells) if not cell and self.near[i]]
        if not candidates:
            candidates = [i for i, cell in enumerate(self.cells) if not cell]
        ranked = self._rank_moves(player, candidates, preferred)
        moves = ranked[:32 if root else 14]
        if root and moves:
            self.root_fallback = moves[0]
        return moves

    def _try_forcing(self, player, remaining, seconds):
        """None means no proof found in this budget, not that the position is safe."""
        if seconds <= 0:
            return None
        try:
            return self._forcing_line(player, remaining,
                min(self.deadline, time.perf_counter() + seconds))
        except _TacticalTimeout:
            return None

    def _forcing_line(self, player, remaining, stop_at):
        """Prove a win using only checks with forced replies and terminal forks.

        Every single winning threat has one mandatory reply. Two distinct
        winning squares finish the proof, provided the defender cannot win now.
        Counterchecks are tested after each real defensive move; no null moves,
        lookup openings or assumptions about a cooperative opponent are used.
        """
        self._check_time()
        if time.perf_counter() >= stop_at:
            raise _TacticalTimeout
        self.forcing_nodes += 1
        key = (self.key, player, remaining)
        if key in self.forcing_cache:
            return self.forcing_cache[key]
        wins, attacks = self._threats(player)
        if wins:
            return (min(wins),)
        other = 3 - player
        enemy_wins = self._wins(other)
        if len(enemy_wins) >= 2:
            return None
        forks = self._forks(attacks)
        if forks and not enemy_wins:
            move = self._rank_moves(player, forks)[0]
            targets = sorted(attacks[move])
            # A representative continuation; every other defense also leaves
            # at least one of the distinct winning squares available.
            return (move, targets[0], targets[1])
        if remaining <= 1 or not attacks:
            return None
        candidates = set(attacks)
        if enemy_wins:
            candidates &= enemy_wins
        for move in self._rank_moves(player, candidates):
            self._check_time()
            if time.perf_counter() >= stop_at:
                raise _TacticalTimeout
            self._push(move, player)
            try:
                if self._wins(other):
                    continue
                targets = self._wins(player)
                if not targets:
                    continue
                reply = min(targets)
                defender_won = self._push(reply, other)
                try:
                    suffix = None if defender_won else self._forcing_line(player, remaining - 2, stop_at)
                finally:
                    self._pop(reply, other)
                if suffix:
                    result = (move, reply) + suffix
                    if len(self.forcing_cache) < 10000:
                        self.forcing_cache[key] = result
                    return result
            finally:
                self._pop(move, player)
        if len(self.forcing_cache) < 10000:
            self.forcing_cache[key] = None
        return None

    def _screen_root(self, candidates, seconds):
        """Exclude only candidates with a verified opponent forcing win.

        Unchecked and inconclusive moves remain candidates. If every generated
        candidate loses, keep playing: a pruned candidate set is not a proof
        that ALL legal moves lose.
        """
        enemy = 3 - self.player_id
        if not self._threats(enemy)[1]:
            return candidates
        stop_at = min(self.deadline, time.perf_counter() + seconds)
        losing = set()
        for move in candidates:
            if time.perf_counter() >= stop_at:
                break
            self._push(move, self.player_id)
            try:
                try:
                    proof = self._forcing_line(enemy, 9, stop_at)
                except _TacticalTimeout:
                    break
            finally:
                self._pop(move, self.player_id)
            if proof:
                losing.add(move)
                alternative = next((m for m in candidates if m not in losing), None)
                if alternative is not None:
                    self.root_fallback = alternative
        remaining = [move for move in candidates if move not in losing]
        if losing:
            self.tactical_info["rejected_forcing_losses"] = len(losing)
        return remaining or candidates

    def _rank_moves(self, player, candidates, preferred=None):
        scores = []
        for i in candidates:
            self._check_time()
            attack = defense = 0
            for w in self.memberships[i]:
                count = self.counts[w]
                if not count[3 - player]:
                    attack += self.weights[count[player] + 1] - self.weights[count[player]]
                if not count[player]:
                    defense += self.weights[count[3 - player] + 1] - self.weights[count[3 - player]]
            scores.append((attack * 10 + defense * 12, self.center[i], i))
        scores.sort(reverse=True)
        moves = [i for _, _, i in scores]
        if preferred in candidates:
            if preferred in moves:
                moves.remove(preferred)
            moves.insert(0, preferred)
        return moves

    def _push(self, cell, player):
        for w in self.memberships[cell]:
            self._change_window_threat(w, -1)
        self.cells[cell] = player
        self.occupied |= 1 << cell
        self.empty_count -= 1
        self.key ^= self.zobrist[cell][player - 1]
        won = False
        for w in self.memberships[cell]:
            count = self.counts[w]
            self.total -= self._window_score(count)
            count[player] += 1
            self.total += self._window_score(count)
            won |= count[player] == self.win_length
            self._change_window_threat(w, 1)
        previous_shapes = []
        for index in self.cell_lines[cell]:
            previous_shapes.append((index, self.line_scores[index]))
            updated = self._line_score(self.lines[index])
            self.shape_total += updated - self.line_scores[index]
            self.line_scores[index] = updated
        self.shape_stack.append(previous_shapes)
        for neighbor in self.neighbors[cell]:
            self.near[neighbor] += 1
        return won

    def _pop(self, cell, player):
        for w in self.memberships[cell]:
            self._change_window_threat(w, -1)
        self.cells[cell] = 0
        self.occupied &= ~(1 << cell)
        self.empty_count += 1
        self.key ^= self.zobrist[cell][player - 1]
        for w in self.memberships[cell]:
            count = self.counts[w]
            self.total -= self._window_score(count)
            count[player] -= 1
            self.total += self._window_score(count)
            self._change_window_threat(w, 1)
        for index, previous in self.shape_stack.pop():
            self.shape_total += previous - self.line_scores[index]
            self.line_scores[index] = previous
        for neighbor in self.neighbors[cell]:
            self.near[neighbor] -= 1

    def _search(self, depth, alpha, beta, player, ply, preferred=None, extensions=6):
        self._check_time()
        self.nodes += 1
        if not self.empty_count:
            return 0, None
        # Check wins even at the horizon to avoid missing an immediate loss.
        wins, attacks = self._threats(player)
        if wins:
            value = self.mate - ply - 1
            return (value if player == self.player_id else -value), min(wins)
        blocks, enemy_attacks = self._threats(3 - player)
        if len(blocks) >= 2:
            value = self.mate - ply - 2
            return (-value if player == self.player_id else value), min(blocks)
        forks = self._forks(attacks)
        if not blocks and forks:
            value = self.mate - ply - 3
            move = self._rank_moves(player, forks)[0]
            return (value if player == self.player_id else -value), move
        if depth == 0:
            unsettled = bool(blocks or self._forks(enemy_attacks))
            if extensions <= 0 or not unsettled:
                return self._evaluate(), None
        original_alpha, original_beta = alpha, beta
        key = (self.key, player)
        # Extension leaves have a different budget and must not reuse normal
        # depth entries or contaminate them with a truncated tactical result.
        cached = self.table.get(key) if depth > 0 else None
        if cached:
            saved_depth, value, flag, move = cached
            preferred = move if preferred is None else preferred
            if saved_depth >= depth:
                if flag == "exact":
                    return value, move
                if flag == "lower":
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value, move
        maximizing = player == self.player_id
        best_value = -self.mate * 2 if maximizing else self.mate * 2
        best_move = None
        for move in self._moves(player, root=(ply == 0), preferred=preferred):
            won = self._push(move, player)
            try:
                if won:
                    value = (self.mate - ply - 1) * (1 if maximizing else -1)
                else:
                    value, _ = self._search(max(0, depth - 1), alpha, beta,
                        3 - player, ply + 1,
                        extensions=extensions - (1 if depth == 0 else 0))
            finally:
                self._pop(move, player)
            if best_move is None or (value > best_value if maximizing else value < best_value):
                best_value, best_move = value, move
            if maximizing:
                alpha = max(alpha, best_value)
            else:
                beta = min(beta, best_value)
            if alpha >= beta:
                break
        flag = "upper" if best_value <= original_alpha else "lower" if best_value >= original_beta else "exact"
        if depth > 0 and len(self.table) < 50000:
            self.table[key] = (depth, best_value, flag, best_move)
        return best_value, best_move
