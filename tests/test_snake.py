"""Pure-Python unit tests for d3_edge_mlx.snake (no mlx.core import)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import unittest
from collections import deque
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from d3_edge_mlx import snake as snake_mod

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


class _GreedyMockDecider:
    """Mock decider implementing D3EdgeMLX.system_one for greedy legal play."""

    model_name = "mock-d3-edge"

    def __init__(self, *, force_direction: str | None = None) -> None:
        self.force_direction = force_direction
        self.calls: list[dict[str, Any]] = []

    def system_one(self, *, state: Any = None, questions: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"state": state, "questions": questions})
        criteria = questions["move"]["criteria"]
        keys = list(criteria)

        if self.force_direction is not None and self.force_direction in criteria:
            probs = {k: (0.91 if k == self.force_direction else 0.03) for k in keys}
            # Re-normalize exactly to 1.0
            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}
            choice = self.force_direction
        else:
            scores: dict[str, float] = {}
            for k in keys:
                desc = str(criteria[k])
                if "eats food" in desc:
                    scores[k] = 100.0
                elif "closer to food" in desc:
                    scores[k] = 30.0
                elif "farther from food" in desc:
                    scores[k] = 5.0
                else:
                    scores[k] = 0.1
            total = sum(scores.values())
            probs = {k: scores[k] / total for k in keys}
            choice = max(keys, key=probs.__getitem__)

        return {
            "model": self.model_name,
            "answers": {
                "move": {
                    "type": "choice",
                    "choice": choice,
                    "probabilities": probs,
                    "confidence": 0.85,
                }
            },
            "usage": {"input_tokens": 96, "output_tokens": 0},
        }


class TestSnakePurePythonIsolation(unittest.TestCase):
    def test_no_mlx_core_imported(self) -> None:
        self.assertNotIn("mlx.core", sys.modules)
        self.assertEqual(snake_mod.DIRECTIONS, ("up", "down", "left", "right"))
        self.assertNotIn("mlx.core", sys.modules)


class TestSnakeBoardAndCollisions(unittest.TestCase):
    def test_deterministic_init_and_validation(self) -> None:
        g1 = snake_mod.SnakeGame(width=12, height=12, seed=42, initial_length=4)
        g2 = snake_mod.SnakeGame(width=12, height=12, seed=42, initial_length=4)
        self.assertEqual(list(g1.body), list(g2.body))
        self.assertEqual(g1.food, g2.food)
        self.assertEqual(len(g1.body), 4)
        self.assertNotIn(g1.food, set(g1.body))

        with self.assertRaises(ValueError):
            snake_mod.SnakeGame(width=3, height=12)
        with self.assertRaises(ValueError):
            snake_mod.SnakeGame(width=4, height=4, initial_length=16)

    def test_wall_reverse_and_body_collisions(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=1, initial_length=4)
        # Put head at top-left (0, 0), body going down-right so 'up'/'left' hit wall,
        # 'down' reverses into body[1], and 'right' hits body segment (1, 0) unless it's tail.
        game.body = deque([(0, 0), (0, 1), (1, 1), (1, 0), (2, 0)])
        game.food = (5, 5)
        self.assertEqual(game.legal_reason("up"), "wall")
        self.assertEqual(game.legal_reason("left"), "wall")
        self.assertEqual(game.legal_reason("down"), "reverse")
        self.assertEqual(game.legal_reason("right"), "body")

        # Moving onto the vacating tail on a non-eating step is legal.
        game.body = deque([(0, 0), (0, 1), (1, 1), (1, 0)])
        self.assertEqual(game.legal_reason("right"), "legal")

        # Stepping into a wall kills the snake and records death_reason.
        ate = game.step("up")
        self.assertFalse(ate)
        self.assertFalse(game.alive)
        self.assertEqual(game.death_reason, "wall")
        with self.assertRaises(RuntimeError):
            game.step("right")

    def test_eating_food_grows_snake_and_increments_score(self) -> None:
        game = snake_mod.SnakeGame(width=8, height=8, seed=3, initial_length=3)
        hx, hy = game.head
        game.food = (hx + 1, hy)
        prev_len = len(game.body)
        ate = game.step("right")
        self.assertTrue(ate)
        self.assertTrue(game.alive)
        self.assertEqual(game.score, 1)
        self.assertEqual(len(game.body), prev_len + 1)
        self.assertNotIn(game.food, set(game.body))

    def test_stall_limit_kills_circling_snake(self) -> None:
        game = snake_mod.SnakeGame(width=4, height=4, seed=7, initial_length=2)
        game.body = deque([(2, 2), (1, 2)])
        game.food = (0, 0)
        # down/right/up/left loops the head around the bottom-right corner
        # without ever reaching food; the stall limit must end the round.
        cycle = ["down", "right", "up", "left"]
        for i in range(game.stall_limit + 1):
            if not game.alive:
                break
            game.step(cycle[i % 4])
        self.assertFalse(game.alive)
        self.assertEqual(game.death_reason, "stall")
        self.assertFalse(game.won)

    def test_stall_counter_resets_on_eat(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=2)
        game.body = deque([(2, 2), (1, 2)])
        game.food = (0, 0)
        game.step("down")
        self.assertEqual(game.steps_since_food, 1)
        game.food = (3, 3)
        ate = game.step("right")
        self.assertTrue(ate)
        self.assertEqual(game.steps_since_food, 0)


class TestEncodingAndSafetyLayer(unittest.TestCase):
    def test_encode_state_and_question_fields(self) -> None:
        game = snake_mod.SnakeGame(width=12, height=12, seed=7, initial_length=4)
        game.food = (game.head[0] + 2, game.head[1] - 1)
        analyses = game.analyze_moves()
        state_text, questions = snake_mod.encode_state_and_question(game, analyses)

        self.assertIn("Board: 12x12", state_text)
        self.assertIn(f"Head: ({game.head[0]},{game.head[1]})", state_text)
        self.assertIn("dx=+2, dy=-1", state_text)
        for d in snake_mod.DIRECTIONS:
            self.assertIn(f"- {d}:", state_text)
        self.assertEqual(questions["move"]["type"], "choice")
        self.assertEqual(list(questions["move"]["criteria"]), list(snake_mod.DIRECTIONS))

        _, legal_q = snake_mod.encode_state_and_question(game, analyses, legal_only=True)
        # Initial snake extends left from head, so "left" is reverse and excluded.
        self.assertNotIn("left", legal_q["move"]["criteria"])
        self.assertIn("right", legal_q["move"]["criteria"])

    def test_safety_layer_prevents_suicidal_proposal(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=4)
        # Place head at top edge y=0 facing right: "up" is wall collision.
        game.body = deque([(3, 0), (2, 0), (1, 0), (0, 0)])
        game.food = (3, 3)

        suicidal_decider = _GreedyMockDecider(force_direction="up")
        unsafe_decision = snake_mod.decide_move(
            suicidal_decider, game, safety_layer=False
        )
        self.assertEqual(unsafe_decision.proposed, "up")
        self.assertEqual(unsafe_decision.executed, "up")
        self.assertFalse(unsafe_decision.intervened)

        safe_decision = snake_mod.decide_move(
            suicidal_decider, game, safety_layer=True
        )
        self.assertEqual(safe_decision.proposed, "up")
        self.assertNotEqual(safe_decision.executed, "up")
        self.assertTrue(safe_decision.intervened)
        self.assertTrue(safe_decision.analyses[safe_decision.executed].safe)

    def test_safety_layer_avoids_dead_end_trap(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=8)
        # Moving left into (0, 0) enters a 2-cell pocket {(0,0), (0,1)} sealed by the body,
        # with the tail (0, 4) unreachable and free_space (2) < len(body) (8).
        game.body = deque(
            [(1, 0), (1, 1), (1, 2), (0, 2), (0, 3), (0, 4), (0, 5), (1, 5)]
        )
        game.food = (0, 1)
        analyses = game.analyze_moves()
        self.assertTrue(analyses["left"].legal)
        self.assertFalse(analyses["left"].safe)
        self.assertTrue(analyses["right"].safe)

        trap_decider = _GreedyMockDecider(force_direction="left")
        decision = snake_mod.decide_move(trap_decider, game, safety_layer=True)
        self.assertEqual(decision.proposed, "left")
        self.assertTrue(decision.intervened)
        self.assertEqual(decision.executed, "right")

    def test_safety_layer_penalizes_recently_visited_cells(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=2)
        game.body = deque([(2, 2), (2, 1)])
        game.food = (5, 5)
        decider = _GreedyMockDecider(force_direction="up")
        # "up" is an illegal reverse, so the layer picks among safe_dirs;
        # with (3,2) visited twice recently, the otherwise-favored "right"
        # is skipped for the less-revisited closer move "down".
        decision = snake_mod.decide_move(
            decider,
            game,
            safety_layer=True,
            recent_positions=[(2, 2), (3, 2), (3, 2)],
        )
        self.assertTrue(decision.intervened)
        self.assertEqual(decision.executed, "down")

    def test_single_pass_cell_is_not_penalized(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=2)
        game.body = deque([(2, 2), (2, 1)])
        game.food = (5, 2)
        decider = _GreedyMockDecider(force_direction="up")
        # A cell visited only once is not "looping": "right" (the only
        # closer move here) stays the pick despite being in the trail.
        decision = snake_mod.decide_move(
            decider, game, safety_layer=True, recent_positions=[(2, 2), (3, 2)]
        )
        self.assertTrue(decision.intervened)
        self.assertEqual(decision.executed, "right")

    def test_safety_layer_never_skips_safe_adjacent_food(self) -> None:
        game = snake_mod.SnakeGame(width=6, height=6, seed=7, initial_length=4)
        game.body = deque([(2, 2), (1, 2), (1, 3), (2, 3)])
        game.food = (3, 2)
        analyses = game.analyze_moves()
        self.assertTrue(analyses["up"].safe)
        self.assertTrue(analyses["up"].tail_reachable)
        self.assertTrue(analyses["right"].eats)
        self.assertTrue(analyses["right"].safe)
        self.assertTrue(analyses["right"].tail_reachable)

        # Even if the model proposes a safe non-eating move, adjacent safe food
        # must be taken immediately rather than circling past it.
        decider = _GreedyMockDecider(force_direction="up")
        decision = snake_mod.decide_move(decider, game, safety_layer=True)
        self.assertEqual(decision.proposed, "up")
        self.assertTrue(decision.intervened)
        self.assertEqual(decision.executed, "right")

    def test_safety_layer_routes_around_body_to_food(self) -> None:
        game = snake_mod.SnakeGame(width=7, height=7, seed=7, initial_length=7)
        # Body forms a vertical barrier along x=3 from y=0..3, so reaching
        # food at (4, 3) from head (2, 3) requires routing below (3, 3) via down.
        game.body = deque(
            [(2, 3), (3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0)]
        )
        game.food = (4, 3)
        analyses = game.analyze_moves()
        self.assertTrue(analyses["up"].safe)
        self.assertTrue(analyses["down"].safe)
        self.assertEqual(analyses["down"].food_distance, 3)
        self.assertEqual(analyses["up"].food_distance, 7)

        decider = _GreedyMockDecider(force_direction="up")
        decision = snake_mod.decide_move(decider, game, safety_layer=True)
        self.assertEqual(decision.proposed, "up")
        self.assertTrue(decision.intervened)
        self.assertEqual(decision.executed, "down")


class TestHeadlessAndRendering(unittest.TestCase):
    def test_headless_cli_outputs_expected_json_stats(self) -> None:
        decider = _GreedyMockDecider()
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            exit_code = snake_mod.main(
                [
                    "--headless",
                    "--steps",
                    "40",
                    "--width",
                    "12",
                    "--height",
                    "12",
                    "--seed",
                    "7",
                    "--safety-layer",
                ],
                decider=decider,
            )
        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout_buf.getvalue())
        for key in (
            "steps",
            "foods_eaten",
            "deaths",
            "moves_per_sec",
            "p50_ms",
            "p95_ms",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["steps"], 40)
        self.assertEqual(payload["deaths"], 0)
        self.assertGreaterEqual(payload["foods_eaten"], 1)
        self.assertGreater(payload["moves_per_sec"], 0.0)
        self.assertGreaterEqual(payload["p50_ms"], 0.0)
        self.assertGreaterEqual(payload["p95_ms"], payload["p50_ms"])
        self.assertEqual(len(decider.calls), 40)
        self.assertNotIn("mlx.core", sys.modules)

    def test_render_frame_contains_board_probabilities_and_metrics(self) -> None:
        game = snake_mod.SnakeGame(width=8, height=8, seed=7, initial_length=4)
        decider = _GreedyMockDecider(force_direction="left")
        decision = snake_mod.decide_move(decider, game, safety_layer=True)
        frame = snake_mod.render_frame(
            game,
            decision,
            {
                "model": "mock-d3-edge",
                "best_score": 3,
                "foods_eaten": 3,
                "deaths": 0,
                "round": 1,
                "interventions": 1,
                "safety_layer": True,
                "moves_per_sec": 24.5,
                "max_speed": False,
                "target_fps": 12.0,
            },
        )
        plain = _strip_ansi(frame)
        self.assertIn("d3-edge-mlx / SYSTEM ONE SNAKE", plain)
        self.assertIn("SCORE 000", plain)
        self.assertIn("24.5 moves/s", plain)
        self.assertIn("SHIELD <- LEFT", plain)
        for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
            self.assertIn(direction, plain)

    def test_cli_quantize_bits_parsing(self) -> None:
        parser = snake_mod.build_parser()
        self.assertIsNone(parser.parse_args([]).quantize_bits)
        self.assertIsNone(parser.parse_args(["--quantize-bits", "none"]).quantize_bits)
        self.assertEqual(parser.parse_args(["--quantize-bits", "4"]).quantize_bits, 4)
        self.assertEqual(parser.parse_args(["--quantize-bits", "8"]).quantize_bits, 8)
        self.assertEqual(parser.parse_args(["--quantize-bits", "mixed"]).quantize_bits, "mixed")
        self.assertEqual(parser.parse_args(["--quantize-bits", "4+8"]).quantize_bits, "mixed")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--quantize-bits", "16"])
        self.assertNotIn("mlx.core", sys.modules)


if __name__ == "__main__":
    unittest.main()
