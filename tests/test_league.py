"""Tests for league opponents and human-like variation."""

import pytest

from pong.env.pong_headless import OpponentType
from pong.league import LeagueEnv

FEATURES = [
    "paddle_velocity",
    "opponent_velocity",
    "intercept_y",
    "time_to_intercept",
]


def test_league_env_uses_frozen_player_action():
    class Player:
        def predict(self, obs, deterministic=True):
            return 2, None

    env = LeagueEnv(
        players={"dummy": Player()},
        scripted_opponents=[],
        obs_features=FEATURES,
        league_seed=0,
    )
    _, info = env.reset(seed=0)
    assert env.agent_controlled_opponent
    _, _, _, _, info = env.step(0)
    assert env._opponent_vy > 0.0
    assert info["league_opponent"] == "dummy"
    env.close()


def test_league_env_supports_planner():
    env = LeagueEnv(
        players={"planner": None},
        scripted_opponents=[],
        obs_features=FEATURES,
        league_seed=0,
    )
    env.reset(seed=0)
    result = env.step(0)
    assert len(result) == 5
    assert result[-1]["league_opponent"] == "planner"
    env.close()


def test_humanlike_master_is_reproducible_and_bounded():
    first = LeagueEnv(
        scripted_opponents=[OpponentType.MASTER_AI],
        humanlike=True,
        league_seed=7,
        obs_features=FEATURES,
    )
    second = LeagueEnv(
        scripted_opponents=[OpponentType.MASTER_AI],
        humanlike=True,
        league_seed=7,
        obs_features=FEATURES,
    )
    first.reset(seed=11)
    second.reset(seed=11)
    assert (
        first.config.master_reaction_delay_steps
        == second.config.master_reaction_delay_steps
    )
    assert 5 <= first.config.master_reaction_delay_steps <= 12
    assert 10.0 <= first.config.master_prediction_error <= 40.0
    assert 0.70 <= first.config.master_speed_multiplier <= 0.95
    assert first.config.master_prediction_error == second.config.master_prediction_error
    assert first.config.master_speed_multiplier == second.config.master_speed_multiplier
    first.close()
    second.close()


def test_league_training_adds_frozen_snapshot(tmp_path):
    from stable_baselines3 import PPO

    from scripts.train_ppo_curriculum import create_league_vec_env, train_league

    class Player:
        def predict(self, obs, deterministic=True):
            return 2, None

    players = {"dummy": Player()}
    env = create_league_vec_env(players, n_envs=1, obs_features=FEATURES)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        policy_kwargs={"net_arch": [16]},
        device="cpu",
        verbose=0,
    )
    model.obs_features = FEATURES.copy()
    model = train_league(
        model,
        players,
        total_timesteps=4,
        snapshot_freq=4,
        n_envs=1,
        save_dir=str(tmp_path / "models"),
        tensorboard_log=str(tmp_path / "tb"),
        seed=0,
    )
    assert (tmp_path / "models" / "student_0_4.zip").exists()
    assert model.training_method == "league_ppo_v1"


def test_league_env_requires_an_opponent():
    with pytest.raises(ValueError, match="at least one opponent"):
        LeagueEnv(players={}, scripted_opponents=[], obs_features=FEATURES)
