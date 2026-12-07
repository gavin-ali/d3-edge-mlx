"""Zero-dependency ANSI real-time Snake decision demo for d3-edge-mlx."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import select
import sys
import termios
import time
import tty
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ._quant import parse_quantize_bits_arg

DIRECTIONS: tuple[str, ...] = ("up", "down", "left", "right")
VECTORS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

# 24-bit ANSI palette (pure stdlib, no rich dependency)
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_CLEAR_ALT_ON = "\x1b[?1049h\x1b[?25l"
_CLEAR_ALT_OFF = "\x1b[?25h\x1b[?1049l"
_HOME = "\x1b[H"
_CLEAR_BELOW = "\x1b[J"
_CLEAR_EOL = "\x1b[K"


def _fg(r: int, g: int, b: int) -> str:
    return f"\x1b[38;2;{r};{g};{b}m"


_C_FG = _fg(227, 243, 239)
_C_MUTED = _fg(118, 146, 154)
_C_DIM = _fg(46, 74, 84)
_C_GRID = _fg(34, 58, 68)
_C_GREEN = _fg(98, 245, 181)
_C_HEAD = _fg(216, 255, 240)
_C_AMBER = _fg(255, 206, 115)
_C_RED = _fg(255, 124, 140)
_C_CYAN = _fg(138, 216, 233)


def _body_color(index: int, total: int) -> str:
    if index == 0:
        return _C_HEAD
    frac = 1.0 - index / max(1, total)
    r = int(20 + 64 * frac)
    g = int(85 + 150 * frac)
    b = int(65 + 100 * frac)
    return _fg(r, g, b)


@dataclass(frozen=True)
class MoveAnalysis:
    """Collision, food-progress, and reachability metadata for one direction."""

    direction: str
    target: tuple[int, int]
    reason: str
    legal: bool
    safe: bool
    eats: bool
    closer: bool
    free_space: int
    tail_reachable: bool = False
    food_distance: Optional[int] = None


@dataclass(frozen=True)
class StepDecision:
    """Single-step model decision and timing record."""

    probabilities: dict[str, float]
    proposed: str
    executed: str
    intervened: bool
    inference_ms: float
    step_ms: float
    input_tokens: int
    analyses: dict[str, MoveAnalysis]


class SnakeGame:
    """Deterministic grid Snake environment supporting any board >= 4x4."""

    def __init__(
        self,
        width: int = 12,
        height: int = 12,
        seed: int = 7,
        initial_length: int = 4,
        stall_limit: Optional[int] = None,
    ) -> None:
        if width < 4 or height < 4:
            raise ValueError(f"Board dimensions must be >= 4, got {width}x{height}")
        capacity = width * height
        if not 2 <= initial_length < capacity:
            raise ValueError(
                f"initial_length must be in [2, {capacity - 1}], got {initial_length}"
            )
        self.width = width
        self.height = height
        self.seed = seed
        self.capacity = capacity
        self.initial_length = initial_length
        # Safety-layer runs cannot die by collision, so a snake circling safe
        # cells would loop forever; starve it out after ``stall_limit`` dry ticks.
        self.stall_limit = (
            stall_limit if stall_limit is not None else 2 * capacity
        )
        self.steps_since_food = 0
        self.rng = random.Random(seed)
        self.body: deque[tuple[int, int]] = self._initial_body()
        self.score = 0
        self.ticks = 0
        self.alive = True
        self.won = False
        self.death_reason: Optional[str] = None
        self.food: Optional[tuple[int, int]] = self._spawn_food()

    def _initial_body(self) -> deque[tuple[int, int]]:
        cx, cy = self.width // 2, self.height // 2
        if self.initial_length <= cx + 1:
            return deque((cx - i, cy) for i in range(self.initial_length))
        # Serpentine fallback for large initial lengths on narrow boards.
        serpentine: list[tuple[int, int]] = []
        for y in range(self.height):
            xs = range(self.width) if y % 2 == 0 else range(self.width - 1, -1, -1)
            for x in xs:
                serpentine.append((x, y))
        mid = len(serpentine) // 2
        start = max(self.initial_length - 1, mid)
        return deque(serpentine[start - i] for i in range(self.initial_length))

    @property
    def head(self) -> tuple[int, int]:
        return self.body[0]

    def _spawn_food(self) -> Optional[tuple[int, int]]:
        occupied = set(self.body)
        empty = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in occupied
        ]
        return self.rng.choice(empty) if empty else None

    def target(self, direction: str) -> tuple[int, int]:
        dx, dy = VECTORS[direction]
        return self.head[0] + dx, self.head[1] + dy

    def legal_reason(self, direction: str) -> str:
        """Return 'legal', 'wall', 'reverse', or 'body' for ``direction``."""
        if direction not in VECTORS:
            raise ValueError(f"Unknown direction: {direction!r}")
        x, y = cell = self.target(direction)
        if not (0 <= x < self.width and 0 <= y < self.height):
            return "wall"
        if len(self.body) >= 2 and cell == self.body[1]:
            return "reverse"
        occupied = set(self.body)
        if cell != self.food:
            occupied.remove(self.body[-1])
        return "body" if cell in occupied else "legal"

    def _post_move_safety(
        self, target: tuple[int, int], eats: bool
    ) -> tuple[bool, int, bool, Optional[int]]:
        """BFS check: reachability to tail, free cells, and shortest path to food."""
        if eats and len(self.body) + 1 == self.capacity:
            return True, 1, True, 0
        new_body = list(self.body)
        if not eats:
            new_body.pop()
        new_body.insert(0, target)
        tail = new_body[-1]
        blocked = set(new_body) - {target}

        dist = {target: 0}
        queue = deque([target])
        tail_reachable = False
        while queue:
            x, y = queue.popleft()
            d = dist[(x, y)]
            for dx, dy in VECTORS.values():
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                nxt = (nx, ny)
                if nxt == tail:
                    tail_reachable = True
                if nxt in blocked or nxt in dist:
                    continue
                dist[nxt] = d + 1
                queue.append(nxt)
        free_space = len(dist)
        safe = tail_reachable or free_space >= len(new_body)
        food_distance = (
            0 if eats else (dist.get(self.food) if self.food is not None else None)
        )
        return safe, free_space, tail_reachable, food_distance

    def analyze_moves(self) -> dict[str, MoveAnalysis]:
        """Analyze all four directions for legality, safety, and food progress."""
        if not self.alive or self.won:
            return {}
        hx, hy = self.head
        fx, fy = self.food if self.food is not None else (hx, hy)
        curr_dist = abs(fx - hx) + abs(fy - hy)
        analyses: dict[str, MoveAnalysis] = {}
        for direction in DIRECTIONS:
            reason = self.legal_reason(direction)
            legal = reason == "legal"
            tgt = self.target(direction)
            eats = self.food is not None and tgt == self.food
            closer = (
                self.food is not None
                and (abs(fx - tgt[0]) + abs(fy - tgt[1])) < curr_dist
            )
            if legal:
                safe, free_space, tail_reachable, food_distance = self._post_move_safety(
                    tgt, eats
                )
            else:
                safe, free_space, tail_reachable, food_distance = False, 0, False, None
            analyses[direction] = MoveAnalysis(
                direction=direction,
                target=tgt,
                reason=reason,
                legal=legal,
                safe=safe,
                eats=eats,
                closer=closer,
                free_space=free_space,
                tail_reachable=tail_reachable,
                food_distance=food_distance,
            )
        return analyses

    def step(self, direction: str) -> bool:
        """Advance one tick in ``direction``. Returns True if food was eaten."""
        if not self.alive or self.won:
            raise RuntimeError("Cannot step a finished game")
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown direction: {direction!r}")
        self.ticks += 1
        reason = self.legal_reason(direction)
        if reason != "legal":
            self.alive = False
            self.death_reason = reason
            return False
        tgt = self.target(direction)
        self.body.appendleft(tgt)
        if self.food is not None and tgt == self.food:
            self.steps_since_food = 0
            self.score += 1
            if len(self.body) == self.capacity:
                self.won = True
                self.food = None
            else:
                self.food = self._spawn_food()
            return True
        self.body.pop()
        self.steps_since_food += 1
        if self.steps_since_food >= self.stall_limit:
            self.alive = False
            self.death_reason = "stall"
        return False

    def snapshot(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "body": [list(cell) for cell in self.body],
            "food": list(self.food) if self.food is not None else None,
            "score": self.score,
            "length": len(self.body),
            "ticks": self.ticks,
            "alive": self.alive,
            "won": self.won,
            "death_reason": self.death_reason,
        }


def encode_state_and_question(
    game: SnakeGame,
    analyses: Mapping[str, MoveAnalysis],
    *,
    legal_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Encode head, food delta, and 4-direction status into a System One request."""
    hx, hy = game.head
    if game.food is not None:
        fx, fy = game.food
        food_line = (
            f"Head: ({hx},{hy}) | Food: ({fx},{fy}) | "
            f"Delta: dx={fx - hx:+d}, dy={fy - hy:+d}"
        )
    else:
        food_line = f"Head: ({hx},{hy}) | Food: none"

    state_lines = [
        f"Board: {game.width}x{game.height} | Score: {game.score} | Length: {len(game.body)}",
        food_line,
        "Moves:",
    ]

    descriptions: dict[str, str] = {}
    for direction in DIRECTIONS:
        info = analyses[direction]
        if not info.legal:
            desc = f"collision ({info.reason})"
        elif info.eats:
            desc = "legal, eats food now"
        elif not info.safe:
            desc = "legal but dead end ahead"
        elif info.closer:
            desc = "legal, closer to food"
        else:
            desc = "legal, farther from food"
        state_lines.append(f"- {direction}: {desc}")
        descriptions[direction] = desc

    if legal_only:
        legal_keys = [d for d in DIRECTIONS if analyses[d].legal]
        candidate_keys = legal_keys if legal_keys else list(DIRECTIONS)
    else:
        candidate_keys = list(DIRECTIONS)

    criteria = {k: descriptions[k] for k in candidate_keys}
    questions = {
        "move": {
            "type": "choice",
            "instructions": (
                "Choose the best legal move toward the food without hitting a wall or body."
            ),
            "criteria": criteria,
        }
    }
    return "\n".join(state_lines), questions


def decide_move(
    decider: Any,
    game: SnakeGame,
    *,
    safety_layer: bool = False,
    legal_only: bool = False,
    recent_positions: Optional[Iterable[tuple[int, int]]] = None,
) -> StepDecision:
    """Query ``decider.system_one`` and apply optional deterministic safety fallback."""
    step_started = time.perf_counter()
    analyses = game.analyze_moves()
    state_text, questions = encode_state_and_question(
        game, analyses, legal_only=legal_only
    )

    infer_started = time.perf_counter()
    result = decider.system_one(state=state_text, questions=questions)
    inference_ms = (time.perf_counter() - infer_started) * 1000.0

    answers = result.get("answers", {})
    move_ans = answers.get("move")
    if not isinstance(move_ans, Mapping) or "error" in move_ans:
        raise RuntimeError(f"Decider returned invalid move answer: {move_ans!r}")

    raw_probs = move_ans.get("probabilities", {})
    probabilities: dict[str, float] = {}
    for d in DIRECTIONS:
        val = float(raw_probs.get(d, 0.0))
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"Invalid probability for {d!r}: {val!r}")
        probabilities[d] = val

    proposed_raw = move_ans.get("choice")
    if isinstance(proposed_raw, str) and proposed_raw in DIRECTIONS:
        proposed = proposed_raw
    else:
        proposed = max(DIRECTIONS, key=probabilities.__getitem__)

    executed = proposed
    if safety_layer:
        # Visit counts for recently occupied head cells; penalizing 2+
        # revisits breaks the safe-but-circular patrol loops a pure
        # reachability check permits, without blocking food approaches.
        recent = Counter(recent_positions) if recent_positions else Counter()
        safe_dirs = [d for d in DIRECTIONS if analyses[d].safe]
        legal_dirs = [d for d in DIRECTIONS if analyses[d].legal]
        tail_safe = [d for d in safe_dirs if analyses[d].tail_reachable]
        safe_pool = tail_safe if tail_safe else safe_dirs
        eats_safe = [d for d in safe_pool if analyses[d].eats]
        if eats_safe:
            if proposed in eats_safe:
                executed = proposed
            else:
                executed = max(
                    eats_safe,
                    key=lambda d: (analyses[d].free_space, probabilities[d]),
                )
        elif safe_pool:
            reachable_food = [
                d for d in safe_pool if analyses[d].food_distance is not None
            ]
            min_food_dist = min(
                (analyses[d].food_distance for d in reachable_food),
                default=None,
            )
            # Only cells visited 2+ times count as "looping" -- a single pass
            # through old ground (e.g. chasing food) must stay unpenalized, and
            # progress toward food is exempt either way.
            fresh_safe = [d for d in safe_pool if recent[analyses[d].target] < 2]
            if min_food_dist is not None:
                proposed_ok = (
                    proposed in safe_pool
                    and analyses[proposed].food_distance == min_food_dist
                    and (
                        recent[analyses[proposed].target] < 2
                        or analyses[proposed].closer
                        or not fresh_safe
                    )
                )
            else:
                proposed_ok = proposed in safe_pool and (
                    recent[analyses[proposed].target] < 2 or not fresh_safe
                )
            if proposed_ok:
                executed = proposed
            else:
                executed = max(
                    safe_pool,
                    key=lambda d: (
                        analyses[d].eats,
                        analyses[d].food_distance is not None,
                        -(
                            analyses[d].food_distance
                            if analyses[d].food_distance is not None
                            else 0
                        ),
                        analyses[d].closer,
                        -recent[analyses[d].target],
                        analyses[d].free_space,
                        probabilities[d],
                    ),
                )
        elif proposed in legal_dirs:
            executed = proposed
        elif legal_dirs:
            executed = max(
                legal_dirs,
                key=lambda d: (
                    -recent[analyses[d].target],
                    probabilities[d],
                    analyses[d].free_space,
                ),
            )

    step_ms = (time.perf_counter() - step_started) * 1000.0
    usage = result.get("usage", {})
    input_tokens = int(usage.get("input_tokens", 0)) if isinstance(usage, Mapping) else 0

    return StepDecision(
        probabilities=probabilities,
        proposed=proposed,
        executed=executed,
        intervened=(executed != proposed),
        inference_ms=inference_ms,
        step_ms=step_ms,
        input_tokens=input_tokens,
        analyses=analyses,
    )


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching ``numpy.percentile``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _move_tag(info: Optional[MoveAnalysis]) -> tuple[str, str]:
    if info is None:
        return "—", _C_MUTED
    if not info.legal:
        return info.reason.upper(), _C_RED
    if info.eats:
        return "+FOOD", _C_AMBER
    if info.closer:
        return "CLOSER", _C_GREEN
    if not info.safe:
        return "TRAP?", _C_AMBER
    return "LEGAL", _C_MUTED


def render_frame(
    game: SnakeGame,
    decision: Optional[StepDecision],
    stats: Mapping[str, Any],
) -> str:
    """Render the colored ANSI board + real-time probability panel as a string."""
    paused = bool(stats.get("paused", False))
    if paused:
        status_text, status_color = "PAUSED", _C_AMBER
    elif game.won:
        status_text, status_color = "BOARD CLEAR", _C_GREEN
    elif not game.alive:
        status_text, status_color = f"DEAD ({game.death_reason or 'crash'})", _C_RED
    else:
        status_text, status_color = "LIVE", _C_GREEN

    board_lines: list[str] = []
    board_lines.append(
        f"  {_C_DIM}┌{'─' * (game.width * 2)}┐{_RESET}"
    )

    body_index = {cell: idx for idx, cell in enumerate(game.body)}
    total_len = len(game.body)
    for y in range(game.height):
        row_cells = [f"  {_C_DIM}│{_RESET}"]
        for x in range(game.width):
            cell = (x, y)
            if cell in body_index:
                color = _body_color(body_index[cell], total_len)
                row_cells.append(f"{color}██{_RESET}")
            elif game.food is not None and cell == game.food:
                row_cells.append(f"{_C_AMBER}● {_RESET}")
            else:
                row_cells.append(f"{_C_GRID}· {_RESET}")
        row_cells.append(f"{_C_DIM}│{_RESET}")
        board_lines.append("".join(row_cells))
    board_lines.append(
        f"  {_C_DIM}└{'─' * (game.width * 2)}┘{_RESET}"
    )

    hx, hy = game.head
    if game.food is not None:
        fx, fy = game.food
        delta_str = f"({fx},{fy}) dx={fx - hx:+d} dy={fy - hy:+d}"
    else:
        delta_str = "none"

    board_lines.append(
        f"  {_C_MUTED}SCORE{_RESET} {_BOLD}{_C_GREEN}{game.score:03d}{_RESET}  "
        f"{_C_MUTED}BEST{_RESET} {_C_FG}{int(stats.get('best_score', game.score)):03d}{_RESET}  "
        f"{_C_MUTED}FOODS{_RESET} {_C_AMBER}{int(stats.get('foods_eaten', 0)):03d}{_RESET}"
    )
    board_lines.append(
        f"  {_C_MUTED}LEN{_RESET} {_C_FG}{total_len}/{game.capacity}{_RESET}  "
        f"{_C_MUTED}ROUND{_RESET} {_C_FG}{int(stats.get('round', 1)):02d}{_RESET}  "
        f"{_C_MUTED}DEATHS{_RESET} {_C_RED if stats.get('deaths', 0) else _C_MUTED}{int(stats.get('deaths', 0))}{_RESET}"
    )
    board_lines.append(
        f"  {_C_MUTED}HEAD{_RESET} {_C_CYAN}({hx},{hy}){_RESET}  "
        f"{_C_MUTED}FOOD{_RESET} {_C_AMBER}{delta_str}{_RESET}"
    )

    # Right-side decision telemetry panel
    panel_lines: list[str] = []
    model_label = str(stats.get("model", "d3-edge-mlx"))
    panel_lines.append(f"{_BOLD}{_C_GREEN}{model_label}{_RESET}  {_C_MUTED}· System One{_RESET}")
    panel_lines.append(f"{_C_FG}NEXT MOVE PROBABILITIES{_RESET}")

    probs = decision.probabilities if decision else {d: 0.0 for d in DIRECTIONS}
    analyses = decision.analyses if decision else game.analyze_moves()
    proposed = decision.proposed if decision else None
    executed = decision.executed if decision else None

    bar_width = 18
    for d in DIRECTIONS:
        p = probs.get(d, 0.0)
        filled = round(max(0.0, min(1.0, p)) * bar_width)
        is_exec = d == executed
        is_prop = d == proposed
        marker = "›" if is_exec else ("*" if is_prop else " ")
        row_color = _C_GREEN if is_exec else (_C_CYAN if is_prop else _C_MUTED)
        bar = f"{row_color}{'█' * filled}{_C_DIM}{'░' * (bar_width - filled)}{_RESET}"
        tag, tag_color = _move_tag(analyses.get(d))
        panel_lines.append(
            f"{row_color}{marker} {d.upper():<5}{_RESET} {bar} {row_color}{p:4.2f}{_RESET} {tag_color}{tag}{_RESET}"
        )

    panel_lines.append("")
    if decision is not None:
        exec_text = decision.executed.upper()
        shield_badge = f"  {_C_AMBER}[SHIELD <- {decision.proposed.upper()}]{_RESET}" if decision.intervened else ""
        panel_lines.append(
            f"{_C_MUTED}EXECUTED  {_RESET} {_BOLD}{_C_GREEN}{exec_text}{_RESET}{shield_badge}"
        )
        panel_lines.append(
            f"{_C_MUTED}STEP TIME {_RESET} {_C_FG}{decision.step_ms:5.1f} ms{_RESET}  "
            f"{_C_MUTED}(infer {decision.inference_ms:4.1f} ms){_RESET}"
        )
        panel_lines.append(
            f"{_C_MUTED}TOKENS    {_RESET} {_C_FG}{decision.input_tokens}{_RESET} in / 0 out"
        )
    else:
        panel_lines.append(f"{_C_MUTED}EXECUTED  {_RESET} —")
        panel_lines.append(f"{_C_MUTED}STEP TIME {_RESET} —")
        panel_lines.append(f"{_C_MUTED}TOKENS    {_RESET} —")

    mps = float(stats.get("moves_per_sec", 0.0))
    max_speed = bool(stats.get("max_speed", False))
    target_fps = float(stats.get("target_fps", 12.0))
    pace_str = "MAX SPEED" if max_speed else f"target {target_fps:.0f} FPS"
    panel_lines.append(
        f"{_C_MUTED}SPEED     {_RESET} {_C_CYAN}{mps:5.1f} moves/s{_RESET}  {_C_MUTED}({pace_str}){_RESET}"
    )

    safety_on = bool(stats.get("safety_layer", False))
    interventions = int(stats.get("interventions", 0))
    safety_str = (
        f"{_C_GREEN}ON{_RESET} {_C_MUTED}(interventions: {interventions}){_RESET}"
        if safety_on
        else f"{_C_MUTED}OFF (raw argmax){_RESET}"
    )
    panel_lines.append(f"{_C_MUTED}SAFETY    {_RESET} {safety_str}")

    # Compose side-by-side layout
    left_col_width = game.width * 2 + 8
    header = (
        f"  {_BOLD}{_C_FG}d3-edge-mlx{_RESET} {_C_MUTED}/ SYSTEM ONE SNAKE{_RESET}"
        + " " * max(2, left_col_width - 31)
        + f"{_BOLD}{status_color}{status_text}{_RESET}"
    )
    divider = f"  {_C_DIM}{'─' * (left_col_width + 44)}{_RESET}"

    rows: list[str] = [header, divider]
    total_rows = max(len(board_lines), len(panel_lines))
    for i in range(total_rows):
        left = board_lines[i] if i < len(board_lines) else ""
        right = panel_lines[i] if i < len(panel_lines) else ""
        # Pad using visible length approximation for aligned rows
        pad = max(2, left_col_width - _visible_len(left))
        rows.append(f"{left}{' ' * pad}{right}{_CLEAR_EOL}")

    rows.append(divider)
    rows.append(
        f"  {_C_MUTED}SPACE pause   S safety   +/- fps   R reset   Q quit{_RESET}{_CLEAR_EOL}"
    )
    return "\n".join(rows)


def _visible_len(text: str) -> int:
    """Length of ``text`` excluding ANSI CSI escape sequences."""
    length = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\x1b" and i + 1 < n and text[i + 1] == "[":
            i += 2
            while i < n and not ("@" <= text[i] <= "~"):
                i += 1
            i += 1
        else:
            length += 1
            i += 1
    return length


class Keyboard:
    """Non-blocking cbreak keyboard reader using Python stdlib only."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._saved: Optional[list[Any]] = None

    def __enter__(self) -> Keyboard:
        if sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def read(self) -> str:
        if self._fd is not None and select.select([sys.stdin], [], [], 0)[0]:
            return os.read(self._fd, 128).decode(errors="ignore")
        return ""

    def __exit__(self, *_: Any) -> None:
        if self._fd is not None and self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)


def run_headless(
    decider: Any,
    *,
    width: int = 12,
    height: int = 12,
    seed: int = 7,
    initial_length: int = 4,
    steps: int = 40,
    safety_layer: bool = False,
    legal_only: bool = False,
    fps: Optional[float] = None,
) -> dict[str, Any]:
    """Run ``steps`` headless steps without a TTY and return summary statistics."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if fps is not None and not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be positive finite, got {fps!r}")

    round_num = 1
    game = SnakeGame(width, height, seed, initial_length)
    trail: deque[tuple[int, int]] = deque(maxlen=game.capacity)
    foods_eaten = 0
    deaths = 0
    interventions = 0
    best_score = 0
    step_times: list[float] = []
    infer_times: list[float] = []

    started = time.perf_counter()
    for _ in range(steps):
        tick_start = time.perf_counter()
        trail.append(game.head)
        decision = decide_move(
            decider,
            game,
            safety_layer=safety_layer,
            legal_only=legal_only,
            recent_positions=trail,
        )
        step_times.append(decision.step_ms)
        infer_times.append(decision.inference_ms)
        if decision.intervened:
            interventions += 1

        ate = game.step(decision.executed)
        if ate:
            foods_eaten += 1
            best_score = max(best_score, game.score)
            trail.clear()

        if not game.alive or game.won:
            if not game.alive:
                deaths += 1
            round_num += 1
            game = SnakeGame(width, height, seed + round_num - 1, initial_length)
            trail = deque(maxlen=game.capacity)

        if fps is not None:
            remaining = (1.0 / fps) - (time.perf_counter() - tick_start)
            if remaining > 0:
                time.sleep(remaining)

    elapsed = time.perf_counter() - started
    return {
        "steps": steps,
        "foods_eaten": foods_eaten,
        "deaths": deaths,
        "rounds": round_num,
        "interventions": interventions,
        "safety_layer": safety_layer,
        "legal_only": legal_only,
        "width": width,
        "height": height,
        "seed": seed,
        "best_score": best_score,
        "elapsed_s": round(elapsed, 4),
        "moves_per_sec": round(steps / elapsed, 2) if elapsed > 0 else 0.0,
        "p50_ms": round(percentile(step_times, 50), 2),
        "p95_ms": round(percentile(step_times, 95), 2),
        "mean_ms": round(sum(step_times) / len(step_times), 2) if step_times else 0.0,
        "infer_p50_ms": round(percentile(infer_times, 50), 2),
        "infer_p95_ms": round(percentile(infer_times, 95), 2),
    }


def run_interactive(
    decider: Any,
    *,
    width: int = 12,
    height: int = 12,
    seed: int = 7,
    initial_length: int = 4,
    fps: float = 12.0,
    max_speed: bool = False,
    steps: Optional[int] = None,
    safety_layer: bool = False,
    legal_only: bool = False,
) -> dict[str, Any]:
    """Run interactive ANSI terminal animation loop."""
    round_num = 1
    game = SnakeGame(width, height, seed, initial_length)
    trail: deque[tuple[int, int]] = deque(maxlen=game.capacity)
    foods_eaten = 0
    deaths = 0
    interventions = 0
    best_score = 0
    steps_done = 0
    paused = False
    target_fps = fps
    step_times: list[float] = []
    infer_times: list[float] = []
    timestamps: deque[float] = deque(maxlen=40)
    last_decision: Optional[StepDecision] = None
    model_name = getattr(decider, "model_name", "d3-edge-mlx")

    started = time.perf_counter()
    sys.stdout.write(_CLEAR_ALT_ON)
    sys.stdout.flush()
    try:
        with Keyboard() as keys:
            while steps is None or steps_done < steps:
                tick_start = time.perf_counter()
                pressed = keys.read()
                lowered = pressed.lower()
                if "q" in lowered or "\x03" in pressed:
                    break
                if " " in pressed:
                    paused = not paused
                if "s" in lowered:
                    safety_layer = not safety_layer
                if "\x1b[a" in pressed or "+" in pressed or "=" in pressed:
                    target_fps = min(120.0, target_fps + 2.0)
                if "\x1b[b" in pressed or "-" in pressed or "_" in pressed:
                    target_fps = max(1.0, target_fps - 2.0)
                if "r" in lowered:
                    round_num += 1
                    game = SnakeGame(width, height, seed + round_num - 1, initial_length)
                    trail = deque(maxlen=game.capacity)
                    last_decision = None

                mps = (
                    (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
                    if len(timestamps) > 1 and timestamps[-1] > timestamps[0]
                    else 0.0
                )
                stats = {
                    "model": model_name,
                    "paused": paused,
                    "best_score": best_score,
                    "foods_eaten": foods_eaten,
                    "deaths": deaths,
                    "round": round_num,
                    "interventions": interventions,
                    "safety_layer": safety_layer,
                    "moves_per_sec": mps,
                    "max_speed": max_speed,
                    "target_fps": target_fps,
                }

                if paused:
                    frame = render_frame(game, last_decision, stats)
                    sys.stdout.write(f"{_HOME}{frame}{_CLEAR_BELOW}")
                    sys.stdout.flush()
                    time.sleep(0.03)
                    continue

                trail.append(game.head)
                decision = decide_move(
                    decider,
                    game,
                    safety_layer=safety_layer,
                    legal_only=legal_only,
                    recent_positions=trail,
                )
                last_decision = decision
                step_times.append(decision.step_ms)
                infer_times.append(decision.inference_ms)
                if decision.intervened:
                    interventions += 1

                now = time.perf_counter()
                timestamps.append(now)
                stats["moves_per_sec"] = (
                    (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
                    if len(timestamps) > 1 and timestamps[-1] > timestamps[0]
                    else 0.0
                )

                frame = render_frame(game, decision, stats)
                sys.stdout.write(f"{_HOME}{frame}{_CLEAR_BELOW}")
                sys.stdout.flush()

                if not max_speed:
                    remaining = (1.0 / target_fps) - (time.perf_counter() - tick_start)
                    if remaining > 0:
                        time.sleep(remaining)

                ate = game.step(decision.executed)
                steps_done += 1
                if ate:
                    foods_eaten += 1
                    best_score = max(best_score, game.score)
                    trail.clear()

                if not game.alive or game.won:
                    if not game.alive:
                        deaths += 1
                    stats["deaths"] = deaths
                    end_frame = render_frame(game, decision, stats)
                    sys.stdout.write(f"{_HOME}{end_frame}{_CLEAR_BELOW}")
                    sys.stdout.flush()
                    if not max_speed:
                        time.sleep(0.6)
                    round_num += 1
                    game = SnakeGame(width, height, seed + round_num - 1, initial_length)
                    trail = deque(maxlen=game.capacity)
                    last_decision = None
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(_CLEAR_ALT_OFF)
        sys.stdout.flush()

    elapsed = time.perf_counter() - started
    return {
        "steps": steps_done,
        "foods_eaten": foods_eaten,
        "deaths": deaths,
        "rounds": round_num,
        "interventions": interventions,
        "safety_layer": safety_layer,
        "legal_only": legal_only,
        "width": width,
        "height": height,
        "seed": seed,
        "best_score": best_score,
        "elapsed_s": round(elapsed, 4),
        "moves_per_sec": round(steps_done / elapsed, 2) if elapsed > 0 else 0.0,
        "p50_ms": round(percentile(step_times, 50), 2),
        "p95_ms": round(percentile(step_times, 95), 2),
        "mean_ms": round(sum(step_times) / len(step_times), 2) if step_times else 0.0,
        "infer_p50_ms": round(percentile(infer_times, 50), 2),
        "infer_p95_ms": round(percentile(infer_times, 95), 2),
    }


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not (math.isfinite(parsed) and parsed > 0.0):
        raise argparse.ArgumentTypeError(f"Expected positive finite number, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d3-edge-mlx-snake",
        description="Real-time Snake System One decision demo powered by d3-edge-mlx.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / "models" / "d3-edge"),
        help="Path to the local d3-edge checkpoint directory",
    )
    parser.add_argument(
        "--quantize-bits",
        type=parse_quantize_bits_arg,
        default=None,
        help="Optional MLX quantization mode (none, 4, 8, or mixed); default BF16",
    )
    parser.add_argument(
        "--permutation-average",
        action="store_true",
        help="Average choice probabilities across original and reversed option orders",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip warm-up forward pass before starting Snake loop",
    )
    parser.add_argument("--width", type=int, default=12, help="Board width (default: 12)")
    parser.add_argument("--height", type=int, default=12, help="Board height (default: 12)")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7)")
    parser.add_argument(
        "--initial-length",
        type=int,
        default=4,
        help="Initial snake length (default: 4)",
    )
    parser.add_argument(
        "--fps",
        type=_positive_float,
        default=12.0,
        help="Target moves per second in interactive mode (default: 12)",
    )
    parser.add_argument(
        "--max-speed",
        action="store_true",
        help="Run at maximum inference speed without FPS pacing",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Stop after N steps (required/default 40 in --headless mode if omitted)",
    )
    parser.add_argument(
        "--safety-layer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable deterministic safety fallback to override colliding/trapping moves",
    )
    parser.add_argument(
        "--legal-only",
        action="store_true",
        help="Pass only legal candidate directions to system_one",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without TTY animation and print JSON statistics",
    )
    parser.add_argument(
        "--headless-fps",
        type=_positive_float,
        default=None,
        help="Optional target moves per second in --headless mode (default: unthrottled)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None, *, decider: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be >= 1")
    try:
        SnakeGame(args.width, args.height, args.seed, args.initial_length)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.headless and not sys.stdout.isatty():
        parser.error("Interactive display requires a TTY. Pass --headless for non-TTY runs.")

    if decider is None:
        from .runtime import D3EdgeMLX

        decider = D3EdgeMLX.from_pretrained(
            args.model_dir,
            quantize_bits=args.quantize_bits,
            permutation_average=args.permutation_average,
        )
        if not args.no_warmup:
            decider.warmup()

    if args.headless:
        steps = 40 if args.steps is None else args.steps
        summary = run_headless(
            decider,
            width=args.width,
            height=args.height,
            seed=args.seed,
            initial_length=args.initial_length,
            steps=steps,
            safety_layer=args.safety_layer,
            legal_only=args.legal_only,
            fps=args.headless_fps,
        )
    else:
        summary = run_interactive(
            decider,
            width=args.width,
            height=args.height,
            seed=args.seed,
            initial_length=args.initial_length,
            fps=args.fps,
            max_speed=args.max_speed,
            steps=args.steps,
            safety_layer=args.safety_layer,
            legal_only=args.legal_only,
        )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
