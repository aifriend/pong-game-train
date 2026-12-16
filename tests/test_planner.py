"""Tests for exact-physics Pong shot planning."""

import numpy as np
import pytest

from pong.env.pong_headless import GameConfig, OpponentType, PongHeadlessEnv
from pong.game.planner import (
    ShotPlanner,
    estimate_opponent_miss_margin,
    plan_shot,
    reachable_envelope,
)


def test_reachable_envelope_respects_momentum_and_boundaries():
    lower, upper = reachable_envelope(
        360.0, 480.0, 0.1, 70.0, 650.0, 480.0, 2400.0, 4800.0
    )
    assert 70.0 <= lower <= 360.0 <= upper <= 650.0
    lower, upper = reachable_envelope(
        360.0, 480.0, 1.0, 70.0, 650.0, 480.0, 2400.0, 4800.0
    )
    assert lower == 70.0
    assert upper == 650.0


def test_plan_shot_is_deterministic_and_reachable():
    env = PongHeadlessEnv(opponent_type=OpponentType.NORMAL_AI)
    env.reset(seed=0)
    env.ball_x = 600.0
    env.ball_y = 360.0
    env.ball_vx = 360.0
    env.ball_vy = 0.0
    first = plan_shot(env)
    second = plan_shot(env)
    assert first is not None
    assert first == second
    assert first.intercept_y == pytest.approx(360.0)
    assert 70.0 <= first.target_y <= 650.0
    assert np.isfinite(first.score)
    assert env.planned_action() in (0, 1, 2)
    env.close()


def test_plan_shot_supports_left_paddle():
    env = PongHeadlessEnv(opponent_type=OpponentType.NORMAL_AI)
    env.reset(seed=0)
    env.ball_x = 360.0
    env.ball_y = 360.0
    env.ball_vx = -360.0
    env.ball_vy = 0.0
    plan = plan_shot(env, "opponent")
    assert plan is not None
    assert 70.0 <= plan.target_y <= 650.0
    env.close()


def test_scoring_candidate_has_no_counter_return_penalty():
    config = GameConfig(
        base_paddle_speed=60.0,
        paddle_acceleration=60.0,
        paddle_deceleration=120.0,
    )
    env = PongHeadlessEnv(opponent_type=OpponentType.SLOW_AI, config=config)
    env.reset(seed=0)
    env.ball_x = 800.0
    env.ball_y = 360.0
    env.ball_vx = 1080.0
    env.ball_vy = 0.0
    env.opponent_y = 70.0
    plan = plan_shot(env)
    assert plan is not None
    assert plan.opponent_miss_margin > 0.0
    assert plan.defensive_miss_margin == 0.0
    env.close()


def test_miss_margin_uses_outgoing_trajectory_and_opponent_motion():
    config = GameConfig(
        base_paddle_speed=60.0,
        paddle_acceleration=60.0,
        paddle_deceleration=120.0,
    )
    env = PongHeadlessEnv(opponent_type=OpponentType.SLOW_AI, config=config)
    env.reset(seed=0)
    env.ball_x = 800.0
    env.ball_y = 360.0
    env.ball_vx = -1080.0
    env.ball_vy = 0.0
    env.opponent_y = 70.0
    assert estimate_opponent_miss_margin(env) > 0.0
    env.ball_vx = 1080.0
    assert estimate_opponent_miss_margin(env) == 0.0
    env.close()


def test_planner_replans_after_intercept_changes():
    env = PongHeadlessEnv(opponent_type=OpponentType.NORMAL_AI)
    planner = ShotPlanner()
    env.reset(seed=0)
    env.ball_x = 600.0
    env.ball_y = 360.0
    env.ball_vx = 360.0
    env.ball_vy = 0.0
    planner.action(env, "player")
    first = planner._plans["player"]
    env.ball_vy = 300.0
    planner.action(env, "player")
    second = planner._plans["player"]
    assert first is not second
    env.close()
