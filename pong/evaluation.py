"""Reusable gameplay metrics and side-swapped player evaluation."""

import time
from typing import Optional

import numpy as np

from pong.env.mirroring import build_mirrored_observation
from pong.env.pong_headless import OpponentType, PongHeadlessEnv

SEED_SETS = {
    "training": 100_000,
    "validation": 800_000,
    "final_test": 1_400_000,
}


def evaluation_seed(
    seed_set: str, episode: int, base_seed: Optional[int] = None
) -> int:
    """Return a deterministic launch seed from a named split or explicit base."""
    if base_seed is not None:
        return base_seed + episode
    return SEED_SETS[seed_set] + episode


class EpisodeMetrics:
    """Accumulate contact, recovery, and inference-latency measurements."""

    def __init__(self):
        self.first_contact_attempts = 0
        self.first_contact_successes = 0
        self.recovery_opportunities = 0
        self.recoveries = 0
        self.action_latencies_ms = []

    def start_episode(self, info: dict):
        self._first_contact_pending = True
        self._previous_hits = info.get("hits", 0)
        self._previous_player_score = info.get("player_score", 0)
        self._previous_opponent_score = info.get("opponent_score", 0)
        self._awaiting_recovery = False

    def record_step(self, info: dict, action_latency_ms: float):
        self.action_latencies_ms.append(action_latency_ms)
        hits = info.get("hits", 0)
        player_score = info.get("player_score", 0)
        opponent_score = info.get("opponent_score", 0)
        player_delta = player_score - self._previous_player_score
        opponent_delta = opponent_score - self._previous_opponent_score

        if self._first_contact_pending:
            if hits > self._previous_hits:
                self.first_contact_attempts += 1
                self.first_contact_successes += 1
                self._first_contact_pending = False
            elif opponent_delta > 0 and hits == 0:
                self.first_contact_attempts += 1
                self._first_contact_pending = False

        if player_delta > 0 and self._awaiting_recovery:
            self.recovery_opportunities += 1
            self.recoveries += 1
            self._awaiting_recovery = False
        if opponent_delta > 0:
            if self._awaiting_recovery:
                self.recovery_opportunities += 1
            self._awaiting_recovery = True

        self._previous_hits = hits
        self._previous_player_score = player_score
        self._previous_opponent_score = opponent_score

    def summary(self) -> dict:
        latencies = np.asarray(self.action_latencies_ms)
        return {
            "first_contact_attempts": self.first_contact_attempts,
            "first_contact_successes": self.first_contact_successes,
            "first_contact_rate": (
                self.first_contact_successes / self.first_contact_attempts
                if self.first_contact_attempts
                else None
            ),
            "recovery_opportunities": self.recovery_opportunities,
            "recoveries": self.recoveries,
            "recovery_rate": (
                self.recoveries / self.recovery_opportunities
                if self.recovery_opportunities
                else None
            ),
            "mean_action_ms": float(latencies.mean()) if len(latencies) else None,
            "p95_action_ms": (
                float(np.percentile(latencies, 95)) if len(latencies) else None
            ),
        }


def evaluate_head_to_head(
    candidate,
    baseline,
    n_episodes: int = 100,
    seed: int = 1_400_000,
    obs_features: Optional[list] = None,
    ball_speed: float = 1.0,
    max_steps: int = 5000,
) -> dict:
    """Evaluate two players with alternating sides in the same environment."""
    features = list(
        obs_features
        if obs_features is not None
        else getattr(candidate, "obs_features", [])
    )
    baseline_features = getattr(baseline, "obs_features", features)
    if list(baseline_features) != features:
        raise ValueError("Head-to-head players must use the same observation features")

    env = PongHeadlessEnv(
        opponent_type=OpponentType.AGENT,
        agent_controlled_opponent=True,
        ball_speed_multiplier=ball_speed,
        max_steps=max_steps,
        obs_features=features,
    )
    wins = losses = draws = leading = trailing = 0
    score_differences = []
    candidate_latencies = []
    baseline_latencies = []

    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        candidate_on_right = episode % 2 == 0
        while True:
            right_player = candidate if candidate_on_right else baseline
            left_player = baseline if candidate_on_right else candidate
            left_obs = build_mirrored_observation(env)

            start = time.perf_counter_ns()
            right_action, _ = right_player.predict(obs, deterministic=True)
            right_latency = (time.perf_counter_ns() - start) / 1_000_000
            start = time.perf_counter_ns()
            left_action, _ = left_player.predict(left_obs, deterministic=True)
            left_latency = (time.perf_counter_ns() - start) / 1_000_000
            if candidate_on_right:
                candidate_latencies.append(right_latency)
                baseline_latencies.append(left_latency)
            else:
                candidate_latencies.append(left_latency)
                baseline_latencies.append(right_latency)

            env.set_opponent_action(int(left_action))
            obs, _, terminated, truncated, info = env.step(int(right_action))
            if terminated or truncated:
                break

        right_score = info["player_score"]
        left_score = info["opponent_score"]
        candidate_score = right_score if candidate_on_right else left_score
        baseline_score = left_score if candidate_on_right else right_score
        score_differences.append(candidate_score - baseline_score)
        if terminated:
            if candidate_score > baseline_score:
                wins += 1
            else:
                losses += 1
        elif candidate_score > baseline_score:
            leading += 1
        elif baseline_score > candidate_score:
            trailing += 1
        else:
            draws += 1

    env.close()
    completed = wins + losses
    return {
        "n_episodes": n_episodes,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "unfinished": n_episodes - completed,
        "leading": leading,
        "trailing": trailing,
        "win_rate": wins / n_episodes,
        "decided_win_rate": wins / completed if completed else None,
        "avg_score_diff": float(np.mean(score_differences)),
        "candidate_p95_action_ms": (
            float(np.percentile(candidate_latencies, 95))
            if candidate_latencies
            else None
        ),
        "baseline_p95_action_ms": (
            float(np.percentile(baseline_latencies, 95)) if baseline_latencies else None
        ),
    }
