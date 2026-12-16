"""Pygame smoke tests (SDL dummy drivers) and evaluate_agent script parsing tests."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from pong.constants import OFFSET, SCREEN_HEIGHT, SCREEN_SIZE, SCREEN_WIDTH
from pong.env.pong_headless import GameConfig, OpponentType, PongHeadlessEnv
from pong.env.wrappers import make_ppo_env
from pong.game.game_object import GameObject
from scripts import evaluate_agent
from scripts.play_against_model import apply_model_action, build_mirrored_obs


@pytest.fixture
def pygame_display():
    pygame.init()
    pygame.display.set_mode(SCREEN_SIZE)
    yield
    pygame.quit()


def test_game_objects_run_frames_with_dummy_video(pygame_display):
    game_manager, player, opponent = GameObject.get_game_object(
        screen_size=SCREEN_SIZE,
        offset=OFFSET,
        screen_width=SCREEN_WIDTH,
        screen_height=SCREEN_HEIGHT,
    )
    for _ in range(30):
        game_manager.background()
        game_manager.run_game()
        pygame.display.update()
    assert player is not None and opponent is not None


def test_make_ppo_env_accepts_enum_and_string():
    from_str = make_ppo_env(opponent_type="medium_ai")
    from_enum = make_ppo_env(opponent_type=OpponentType.MEDIUM_AI)
    assert from_str.unwrapped.opponent_type == OpponentType.MEDIUM_AI
    assert from_enum.unwrapped.opponent_type == OpponentType.MEDIUM_AI


def test_medium_ai_has_benchmark():
    assert OpponentType.MEDIUM_AI in evaluate_agent.BENCHMARKS


def test_evaluate_agent_cli_accepts_medium_ai(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate_agent", "--opponent", "medium_ai"])
    monkeypatch.setattr(
        evaluate_agent,
        "load_model",
        lambda path: (_ for _ in ()).throw(FileNotFoundError("no weights")),
    )
    assert evaluate_agent.main() == 1
    assert "no weights" in capsys.readouterr().out


def test_evaluate_agent_cli_rejects_unknown_opponent(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate_agent", "--opponent", "bogus_ai"])
    with pytest.raises(SystemExit) as exc:
        evaluate_agent.main()
    assert exc.value.code == 2


def test_graphical_motion_is_consistent_across_frame_rates(pygame_display):
    def create():
        manager, player, _ = GameObject.get_game_object(
            screen_size=SCREEN_SIZE,
            offset=OFFSET,
            screen_width=SCREEN_WIDTH,
            screen_height=SCREEN_HEIGHT,
        )
        ball = manager.ball_group.sprite
        ball._x = 480.0
        ball._y = 200.0
        ball._sync_position()
        ball.speed_x = 1200.0
        ball.speed_y = 90.0
        ball.score_time = -1000
        player.input_direction = 1
        return manager, player, ball

    manager_30, player_30, ball_30 = create()
    manager_120, player_120, ball_120 = create()
    player_30.update(None, 1.0 / 30.0)
    ball_30.update(manager_30, 1.0 / 30.0)
    for _ in range(4):
        player_120.update(None, 1.0 / 120.0)
        ball_120.update(manager_120, 1.0 / 120.0)

    assert player_30._y == pytest.approx(player_120._y, abs=1.0)
    assert player_30.velocity == pytest.approx(player_120.velocity)
    assert ball_30._x == pytest.approx(ball_120._x)
    assert ball_30._y == pytest.approx(ball_120._y)

    player_30._y = OFFSET + player_30.rect.height / 2
    player_30.velocity = -100.0
    player_30.screen_constrain()
    assert player_30.velocity == 0.0


def test_mirrored_play_exposes_velocity_and_uses_agent_momentum():
    features = [
        "paddle_velocity",
        "opponent_velocity",
        "intercept_y",
        "time_to_intercept",
    ]
    env = PongHeadlessEnv(
        opponent_type=OpponentType.AGENT,
        agent_controlled_opponent=True,
        config=GameConfig(obs_features=tuple(features)),
    )
    env.reset(seed=0)
    initial_y = env.opponent_y
    apply_model_action(env, 2)
    assert env.opponent_y == initial_y
    env.step(1)
    mirrored = build_mirrored_obs(env)
    assert mirrored.shape == (13,)
    assert np.isfinite(mirrored).all()
    assert mirrored[9] == pytest.approx(env._opponent_vy / env.config.base_paddle_speed)
    assert mirrored[10] == pytest.approx(env._player_vy / env.config.base_paddle_speed)
    assert env._opponent_vy > 0.0
    env.close()


def test_expert_benchmark_measures_defensive_survival():
    result = {"n_episodes": 20, "losses": 2, "win_rate": 0.0}
    metric, benchmark, name = evaluate_agent.benchmark_status(
        OpponentType.EXPERT_AI, result
    )
    assert metric == pytest.approx(0.90)
    assert benchmark == pytest.approx(0.80)
    assert name == "survival"


def test_evaluators_share_default_step_cap():
    import inspect

    from scripts.train_ppo_curriculum import evaluate_model

    standalone_default = (
        inspect.signature(evaluate_agent.evaluate_against_opponent)
        .parameters["max_steps"]
        .default
    )
    training_default = inspect.signature(evaluate_model).parameters["max_steps"].default
    assert standalone_default == training_default == 5000
