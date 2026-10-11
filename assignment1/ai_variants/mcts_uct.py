"""Standalone offline AI; shared 2.2 evaluation, rewritten search."""
import math
import random
import time
NAME = 'MCTS UCT 1.0'
ENGINE_VERSION = 'MCTS UCT 1.0'
class _SearchTimeout(Exception):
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

    def _prepare(self, board, duration):
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("Board dimensions mismatch")
        self.cells = [v for row in board for v in row]
        if any(v not in (0, 1, 2) for v in self.cells):
            raise ValueError("Invalid stone")
        empty = [i for i, v in enumerate(self.cells) if not v]
        if not empty:
            raise ValueError("Full board")
        self.root_fallback = max(empty, key=lambda i: self.center[i])
        self.deadline = time.perf_counter() + max(0, duration - max(.015, duration * .1))
        self.nodes = 0
        self.root_candidates = None
        self.counts = [[0, 0, 0] for _ in self.windows]
        self.near = [0] * (n*n)
        self.key = self.occupied = 0
        self.empty_count = len(empty)
        self.table = {}
        self.threat_cache = {}
        self.win_refs = [{}, {}, {}]
        self.follow_refs = [{}, {}, {}]
        self.shape_cache = {}
        self.shape_stack = []
        for i, v in enumerate(self.cells):
            if v:
                self.occupied |= 1 << i
                self.key ^= self.zobrist[i][v-1]
                for w in self.memberships[i]:
                    self.counts[w][v] += 1
                for j in self.neighbors[i]:
                    self.near[j] += 1
        self.total = sum(self._window_score(c) for c in self.counts)
        for w in range(len(self.windows)):
            self._change_window_threat(w, 1)
        self.line_scores = [self._line_score(line) for line in self.lines]
        self.shape_total = sum(self.line_scores)
        return empty

    def get_move(self, board, last_opponent_move, time_limit):
        start = time.perf_counter()
        self.last_stats = {}
        empty = self._prepare(board, max(0, float(time_limit)))
        best = self.root_fallback
        if len(empty) != self.board_size**2:
            try:
                moves = self._moves(self.player_id, root=True)
                best = moves[0]
                self.root_fallback = best
                if len(moves) > 1 and not self._wins(self.player_id):
                    best = self._choose(moves)
            except _SearchTimeout:
                best = self.root_fallback
        self.last_stats.update(version=ENGINE_VERSION, nodes=self.nodes,
                               seconds=time.perf_counter()-start)
        return divmod(best, self.board_size)

    def _choose(self, moves):
        # Values always use the root player's perspective; opponent UCT nodes
        # maximize 1-Q. No minimax or alpha-beta is called by this variant.
        rng = random.Random(getattr(self, 'seed', 20261009) ^ self.key ^ self.player_id)
        root = _Node(self.player_id, moves)
        completed = 0
        try:
            while True:
                self._check_time()
                node, path, played = root, [root], []
                reward = None
                try:
                    while node.terminal is None:
                        self._check_time()
                        if node.moves is None:
                            node.moves = self._moves(node.player)
                        # Progressive widening lets early simulations go deeper.
                        width = min(len(node.moves), 2 + int(math.sqrt(node.visits+1)))
                        if len(node.children) < width:
                            move = node.moves[len(node.children)]
                            won = self._push(move, node.player)
                            played.append((move, node.player))
                            child = _Node(3-node.player, None)
                            if won:
                                child.terminal = float(node.player == self.player_id)
                            elif not self.empty_count:
                                child.terminal = .5
                            node.children[move] = child
                            node = child
                            path.append(node)
                            break
                        log_n = math.log(node.visits+1)
                        def uct(item):
                            child = item[1]
                            q = child.value / child.visits if child.visits else .5
                            if node.player != self.player_id:
                                q = 1-q
                            return q + 1.1*math.sqrt(log_n/max(1, child.visits))
                        move, child = max(node.children.items(), key=uct)
                        self._push(move, node.player)
                        played.append((move, node.player))
                        node = child
                        path.append(node)
                    reward = node.terminal
                    if reward is None:
                        player = node.player
                        for _ in range(10):
                            self._check_time()
                            if not self.empty_count:
                                reward = .5
                                break
                            choices = self._moves(player)
                            # Tactical move generation preserves immediate wins,
                            # forced blocks and fork defenses in every rollout.
                            count = min(4, len(choices))
                            move = rng.choices(choices[:count], [1/(i+1)**2 for i in range(count)])[0]
                            won = self._push(move, player)
                            played.append((move, player))
                            if won:
                                reward = float(player == self.player_id)
                                break
                            player = 3-player
                        if reward is None:
                            scale = self.weights[self.win_length-1]*8
                            reward = .5 + .45*math.tanh(self._evaluate()/scale)
                finally:
                    for move, player in reversed(played):
                        self._pop(move, player)
                for item in path:
                    item.visits += 1
                    item.value += reward
                completed += 1
                self.nodes += len(path)
                self.root_fallback = max(root.children, key=lambda m: (
                    root.children[m].visits, root.children[m].value/max(1, root.children[m].visits)))
        finally:
            self.last_stats.update(simulations=completed,
                root=[{'move': divmod(m, self.board_size), 'visits': c.visits,
                       'value': c.value/max(1, c.visits)} for m,c in root.children.items()])

class _Node:
    def __init__(self, player, moves):
        self.player, self.moves = player, moves
        self.children = {}
        self.visits, self.value, self.terminal = 0, 0.0, None
