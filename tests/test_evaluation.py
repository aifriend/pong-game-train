"""Tests for reusable seed splits, episode metrics, and head-to-head play."""

import numpy as np

from pong.env.mirroring import build_mirrored_observation
from pong.env.pong_headless import GameConfig, OpponentType, PongHeadlessEnv
from pong.evaluation import (
    EpisodeMetrics,
    SEED_SETS,
    evaluate_head_to_head,
    evaluation_seed,
)
from scripts.play_against_model import build_mirrored_obs

FEATURES = [
    "paddle_velocity",
    "opponent_velocity",
    "intercept_y",
    "time_to_intercept",
]


def test_seed_sets_are_disjoint_and_explicit_seed_wins():
    ranges = {
        name: {evaluation_seed(name, episode) for episode in range(1000)}
        for name in SEED_SETS
    }
    names = list(ranges)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert ranges[first].isdisjoint(ranges[second])
    assert evaluation_seed("validation", 3, 123) == 126


def test_episode_metrics_track_contact_recovery_and_latency():
    metrics = EpisodeMetrics()
    metrics.start_episode({"hits": 0, "player_score": 0, "opponent_score": 0})
    metrics.record_step({"hits": 0, "player_score": 0, "opponent_score": 1}, 1.0)
    metrics.record_step({"hits": 0, "player_score": 1, "opponent_score": 1}, 2.0)
    metrics.record_step({"hits": 0, "player_score": 1, "opponent_score": 2}, 3.0)
    metrics.record_step({"hits": 0, "player_score": 1, "opponent_score": 3}, 4.0)
    metrics.start_episode({"hits": 0, "player_score": 0, "opponent_score": 0})
    metrics.record_step({"hits": 1, "player_score": 0, "opponent_score": 0}, 5.0)
    summary = metrics.summary()
    assert summary["first_contact_attempts"] == 2
    assert summary["first_contact_rate"] == 0.5
    assert summary["recovery_opportunities"] == 2
    assert summary["recoveries"] == 1
    assert summary["recovery_rate"] == 0.5
    assert summary["mean_action_ms"] == 3.0
    assert summary["p95_action_ms"] > 0.0


def test_mirroring_helper_matches_playback_wrapper():
    env = PongHeadlessEnv(config=GameConfig(obs_features=tuple(FEATURES)))
    env.reset(seed=42)
    env.step(2)
    assert np.array_equal(build_mirrored_observation(env), build_mirrored_obs(env))
    env.close()


def test_head_to_head_runs_side_swapped_episodes():
    class ConstantPlayer:
        def __init__(self, action):
            self.action = action
            self.obs_features = FEATURES
            env = PongHeadlessEnv(obs_features=FEATURES)
            self.observation_space = env.observation_space
            env.close()

        def predict(self, obs, deterministic=True):
            return self.action, None

    result = evaluate_head_to_head(
        ConstantPlayer(2),
        ConstantPlayer(0),
        n_episodes=4,
        seed=123,
        obs_features=FEATURES,
        max_steps=50,
    )
    assert result["n_episodes"] == 4
    assert result["unfinished"] == 4
    assert result["wins"] == 0
    assert result["losses"] == 0
    assert result["candidate_p95_action_ms"] >= 0.0
    assert result["baseline_p95_action_ms"] >= 0.0
