#!/usr/bin/env python3
"""
PPO Training Script with 5-Phase Curriculum for Pong.

This script uses Stable-Baselines3 PPO with a graduated curriculum
to train an agent that focuses on WINNING games rather than rallying.

Curriculum Phases:
1. Easy Wins (100K)   - SLOW_AI (40% speed), 0.6x ball, high hit reward
2. Beginner (100K)    - BEGINNER_AI (55% speed), 0.7x ball, moderate hit reward
3. Medium (150K)      - MEDIUM_AI (65% speed), 0.8x ball, low hit reward
4. Competitive (200K) - NORMAL_AI (70% speed), 0.9x ball, low hit reward
5. Master (300K)      - Mixed opponents, Reactive win gate, Expert survival, 1.0x ball

Key features:
- Gradual opponent speed ramp with small increments (~10% each)
- Graduated reward shaping: high hit+pressure → pure win-focus
- Pressure shaping paid once per return (1.0 decaying to 0.5), not per step
- Learning rate & entropy decay across phases
- Regression detection (stops if agent forgets basics)
- Parallel environments for faster training
- Second-based ball motion and momentum-based paddles with velocity observations
- Predictive-teacher warm start with DAgger student-trajectory labels
- Greedy, completed-game evaluation with reproducible launch seeds

Usage:
    python scripts/train_ppo_curriculum.py [--phase 1|2|3|4|5]
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from pong.env.pong_headless import (
    SUPPORTED_OBS_FEATURES,
    OpponentType,
    PongHeadlessEnv,
)
from pong.env.wrappers import WinFocusedRewardWrapper, EpisodeStatsWrapper
from pong.ensemble import load_player
from pong.evaluation import EpisodeMetrics
from pong.league import LeagueEnv

# 5-Phase Curriculum Configuration
# Small difficulty increments (~10% speed per phase) + graduated reward shaping
# pressure_scale is the WHOLE payment for one return, not a per-step rate; a
# perfectly placed return pays the full value, so 1.0 is worth 20% of the 5.0
# point reward. Retuned for one-shot payment: the inherited 0.15 -> 0.08 values
# dated from per-step accumulation and left the placement signal at ~3% of a
# point, effectively switched off.
# hit_reward should fade gradually so the agent always has learning signal.
CURRICULUM_PHASES = {
    1: {
        "name": "Easy Wins",
        "opponent_type": OpponentType.SLOW_AI,
        "obs_features": [
            "paddle_velocity",
            "opponent_velocity",
            "intercept_y",
            "time_to_intercept",
        ],
        "ball_speed": 0.6,
        "timesteps": 100_000,
        "target_win_rate": 0.60,
        "description": "Learn basics: hitting ball + scoring against slow AI",
        # Strong hit reward to bootstrap motor skills + strong pressure for offense
        "hit_reward": 0.5,
        "tracking_reward": 0.02,
        "pressure_scale": 1.0,
        "step_penalty": 0.001,
        # Hyperparameters - high LR for fast initial learning
        "learning_rate": 3e-4,
        "ent_coef": 0.05,
    },
    2: {
        "name": "Beginner",
        "opponent_type": OpponentType.BEGINNER_AI,
        "obs_features": [
            "paddle_velocity",
            "opponent_velocity",
            "intercept_y",
            "time_to_intercept",
        ],
        "ball_speed": 0.7,
        "timesteps": 100_000,
        "target_win_rate": 0.50,
        "description": "Transfer skills to slightly faster opponent",
        # Reduced hit reward, maintained pressure
        "hit_reward": 0.3,
        "tracking_reward": 0.02,
        "pressure_scale": 1.0,
        "step_penalty": 0.001,
        # Hyperparameters
        "learning_rate": 2.5e-4,
        "ent_coef": 0.04,
    },
    3: {
        "name": "Medium",
        "opponent_type": OpponentType.MEDIUM_AI,
        "obs_features": [
            "paddle_velocity",
            "opponent_velocity",
            "intercept_y",
            "time_to_intercept",
        ],
        "ball_speed": 0.8,
        "timesteps": 150_000,
        "target_win_rate": 0.40,
        "description": "Learn offensive placement against competent opponent",
        # Low hit reward - transitioning to win-focused
        "hit_reward": 0.1,
        "tracking_reward": 0.015,
        "pressure_scale": 0.8,
        "step_penalty": 0.001,
        # Hyperparameters
        "learning_rate": 1.5e-4,
        "ent_coef": 0.03,
    },
    4: {
        "name": "Competitive",
        "opponent_type": OpponentType.NORMAL_AI,
        "obs_features": [
            "paddle_velocity",
            "opponent_velocity",
            "intercept_y",
            "time_to_intercept",
        ],
        "ball_speed": 0.9,
        "timesteps": 200_000,
        "target_win_rate": 0.30,
        "description": "Beat a fast opponent with near-full ball speed",
        # Keep small hit reward to prevent value function collapse
        "hit_reward": 0.05,
        "tracking_reward": 0.01,
        "pressure_scale": 0.65,
        "step_penalty": 0.001,
        # Hyperparameters - VERY low LR to prevent catastrophic forgetting
        "learning_rate": 5e-5,
        "ent_coef": 0.015,
    },
    5: {
        "name": "Master",
        "opponent_type": OpponentType.EXPERT_AI,
        "obs_features": [
            "paddle_velocity",
            "opponent_velocity",
            "intercept_y",
            "time_to_intercept",
        ],
        "ball_speed": 1.0,
        "timesteps": 300_000,
        "target_win_rate": 0.60,
        "evaluation_opponent": OpponentType.MASTER_AI,
        "description": "Win against the beatable master while training survival against Expert",
        "hit_reward": 0.05,
        "tracking_reward": 0.01,
        "pressure_scale": 0.5,
        "step_penalty": 0.001,
        "learning_rate": 3e-5,
        "ent_coef": 0.01,
        "n_steps": 2048,
        "batch_size": 256,
        "gamma": 0.995,
        "mixed_opponents": [
            (OpponentType.EXPERT_AI, 1.0, 2),
            (OpponentType.MASTER_AI, 1.0, 2),
            (OpponentType.REACTIVE_AI, 1.0, 2),
            (OpponentType.NORMAL_AI, 0.9, 2),
        ],
    },
}

NUM_PHASES = len(CURRICULUM_PHASES)

# Keys a coach overrides file may set per phase. Anything else is rejected so a
# malformed proposal fails loudly instead of silently doing nothing.
OVERRIDABLE_KEYS = {
    "hit_reward",
    "tracking_reward",
    "pressure_scale",
    "step_penalty",
    "learning_rate",
    "ent_coef",
    "timesteps",
    "ball_speed",
    "obs_features",
    # PPO constructor knobs. These only take effect when a phase creates a new
    # model; a model loaded from a previous phase keeps its original values.
    "n_steps",
    "batch_size",
    "clip_range",
}


def apply_overrides(overrides: dict) -> list:
    """
    Merge a coach overrides file into CURRICULUM_PHASES.

    Expected shape: {"phases": {"1": {"hit_reward": 0.4, ...}, ...}}.
    Returns a list of human-readable change lines. Raises ValueError on
    unknown phases or keys.
    """
    changes = []
    phases = overrides.get("phases", {})
    for phase_str, values in phases.items():
        try:
            phase = int(phase_str)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid phase key in overrides: {phase_str!r}")
        if phase not in CURRICULUM_PHASES:
            raise ValueError(f"Overrides target unknown phase {phase}")

        unknown = set(values) - OVERRIDABLE_KEYS
        if unknown:
            raise ValueError(
                f"Unknown override keys for phase {phase}: {sorted(unknown)}; "
                f"allowed: {sorted(OVERRIDABLE_KEYS)}"
            )

        config = CURRICULUM_PHASES[phase]
        for key, value in values.items():
            old = config.get(key)
            if old == value:
                continue
            config[key] = value
            changes.append(f"phase {phase}: {key} {old!r} -> {value!r}")

    return changes


class CurriculumCallback(BaseCallback):
    """
    Callback for curriculum phase transitions and logging.

    Tracks win rates with clean, single-line progress updates.
    """

    def __init__(
        self,
        phase: int,
        target_win_rate: float,
        log_freq: int = 10000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.phase = phase
        self.target_win_rate = target_win_rate
        self.log_freq = log_freq

        # Tracking
        self.wins = 0
        self.games = 0
        self.last_log_step = 0

    def _on_step(self) -> bool:
        """Called at each step."""
        # Check for episode completions in info
        if self.locals.get("infos"):
            for info in self.locals["infos"]:
                if "episode_stats" in info:
                    stats = info["episode_stats"]
                    if stats["won"]:
                        self.wins += 1
                    self.games += 1

        # Periodic progress update (single line)
        if self.num_timesteps - self.last_log_step >= self.log_freq:
            self._log_progress()
            self.last_log_step = self.num_timesteps

        return True

    def _log_progress(self):
        """Log training progress as single line."""
        if self.games == 0:
            return

        win_rate = self.wins / self.games
        target = self.target_win_rate

        # Single line progress: Steps | Games | Win Rate | Target
        status = "✓" if win_rate >= target else " "
        print(
            f"  {self.num_timesteps:>8,} steps | {self.games:>4} games | "
            f"Win: {win_rate*100:>5.1f}% / {target*100:.0f}% {status}"
        )

        # Log to tensorboard silently
        if self.logger:
            self.logger.record("curriculum/win_rate", win_rate)
            self.logger.record("curriculum/games", self.games)

    def _on_training_end(self):
        """Called when training ends."""
        pass  # Summary handled by train_phase


class WinRateLoggingCallback(BaseCallback):
    """Silent callback to log win rates to tensorboard only."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_wins = []

    def _on_step(self) -> bool:
        # Track wins silently for tensorboard
        if self.locals.get("infos"):
            for info in self.locals["infos"]:
                if (
                    info.get("player_score", 0) >= 3
                    or info.get("opponent_score", 0) >= 3
                ):
                    won = info.get("player_score", 0) > info.get("opponent_score", 0)
                    self.episode_wins.append(1.0 if won else 0.0)

                    # Log to tensorboard every 50 games
                    if len(self.episode_wins) % 50 == 0 and self.logger:
                        self.logger.record(
                            "rollout/win_rate", np.mean(self.episode_wins[-50:])
                        )

        return True


class RegressionDetectionCallback(BaseCallback):
    """
    Stops training if agent regresses on easy opponents.

    Periodically evaluates against SLOW_AI. If win rate drops below
    threshold, training is stopped to prevent catastrophic forgetting.
    Sets `regression_detected` flag so outer loop can also halt.
    """

    def __init__(
        self,
        check_freq: int = 50000,
        min_slow_ai_wr: float = 0.50,
        n_eval_episodes: int = 10,
        phase: int = 1,
        verbose: int = 0,
        obs_features: Optional[list] = None,
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.min_slow_ai_wr = min_slow_ai_wr
        self.n_eval_episodes = n_eval_episodes
        self.phase = phase
        self.obs_features = obs_features
        self._last_check = 0
        self.regression_detected = False

    def _on_training_start(self) -> None:
        self._last_check = self.num_timesteps

    def _on_step(self) -> bool:
        # Only check in phases 2+ (phase 1 IS the easy opponent)
        if self.phase < 2:
            return True

        if self.num_timesteps - self._last_check >= self.check_freq:
            self._last_check = self.num_timesteps

            results = evaluate_model(
                self.model,
                OpponentType.SLOW_AI,
                ball_speed=0.6,
                n_episodes=self.n_eval_episodes,
                deterministic=True,
                verbose=False,
                seed=730000,
                obs_features=self.obs_features,
            )

            if results["win_rate"] < self.min_slow_ai_wr:
                print(
                    f"\n⚠️  REGRESSION DETECTED: {results['win_rate']*100:.0f}% vs SLOW_AI "
                    f"(< {self.min_slow_ai_wr*100:.0f}% threshold)"
                )
                print("  Stopping phase to prevent catastrophic forgetting.")
                self.regression_detected = True
                return False  # Stop current model.learn()

        return True


def make_ppo_env(
    opponent_type: OpponentType,
    ball_speed: float = 1.0,
    max_score: int = 3,
    max_steps: int = 5000,
    hit_reward: float = 1.0,
    tracking_reward: float = 0.01,
    pressure_scale: float = 0.0,
    step_penalty: float = 0.0,
    obs_features: Optional[list] = None,
) -> gym.Env:
    """
    Create a single Pong environment for PPO training.

    Uses offensive pressure shaping rewards. Hit rewards disabled by default.

    Args:
        opponent_type: Type of opponent AI
        ball_speed: Ball speed multiplier
        max_score: Points needed to win
        max_steps: Maximum steps per episode
        hit_reward: Reward for hitting ball (0 by default)
        tracking_reward: Reward for good positioning
        pressure_scale: Reward for pressuring opponent
        step_penalty: Per-step penalty

    Returns:
        Wrapped Pong environment
    """
    # Create base environment (headless, PPO-optimized)
    env = PongHeadlessEnv(
        ball_speed_multiplier=ball_speed,
        opponent_type=opponent_type,
        max_score=max_score,
        max_steps=max_steps,
        obs_features=obs_features,
    )

    # Apply reward wrapper
    env = WinFocusedRewardWrapper(
        env,
        point_reward=5.0,
        win_bonus=10.0,
        hit_reward=hit_reward,
        tracking_reward=tracking_reward,
        pressure_scale=pressure_scale,
        step_penalty=step_penalty,
    )

    # Add episode stats tracking
    env = EpisodeStatsWrapper(env)

    return env


def create_vec_env(
    opponent_type: OpponentType,
    ball_speed: float,
    n_envs: int = 4,
    use_subproc: bool = False,  # DummyVecEnv is more stable
    hit_reward: float = 1.0,
    tracking_reward: float = 0.01,
    pressure_scale: float = 0.0,
    step_penalty: float = 0.0,
    obs_features: Optional[list] = None,
) -> SubprocVecEnv:
    """
    Create vectorized environments for parallel training.

    Args:
        opponent_type: Type of opponent AI
        ball_speed: Ball speed multiplier
        n_envs: Number of parallel environments
        use_subproc: Use subprocess vectorization (faster but more memory)
        hit_reward: Reward for hitting ball
        tracking_reward: Reward for tracking ball
        pressure_scale: Reward for pressuring opponent
        step_penalty: Per-step penalty

    Returns:
        Vectorized environment
    """

    def make_env_fn() -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            env = make_ppo_env(
                opponent_type=opponent_type,
                ball_speed=ball_speed,
                max_score=3,  # Shorter games for faster training
                max_steps=5000,
                hit_reward=hit_reward,
                tracking_reward=tracking_reward,
                pressure_scale=pressure_scale,
                step_penalty=step_penalty,
                obs_features=obs_features,
            )
            env = Monitor(env)
            return env

        return _init

    env_fns = [make_env_fn() for _ in range(n_envs)]

    if use_subproc:
        return SubprocVecEnv(env_fns)
    else:
        return DummyVecEnv(env_fns)


def create_mixed_vec_env(
    opponent_mix: list,
    n_envs: int = 8,
    hit_reward: float = 0.05,
    tracking_reward: float = 0.01,
    pressure_scale: float = 0.08,
    step_penalty: float = 0.001,
    obs_features: Optional[list] = None,
) -> DummyVecEnv:
    """
    Create vectorized environments with mixed opponents.

    Distributes opponents across parallel envs to prevent catastrophic
    forgetting when training against hard opponents. E.g., 4 envs face
    REACTIVE_AI while 4 face NORMAL_AI/MEDIUM_AI for skill retention.

    Args:
        opponent_mix: List of (OpponentType, ball_speed, count) tuples.
            Sum of counts must equal n_envs.
        n_envs: Total parallel environments (must match sum of counts).
        hit_reward: Reward for hitting ball.
        tracking_reward: Reward for tracking ball.
        pressure_scale: Reward for pressuring opponent.
        step_penalty: Per-step penalty.

    Returns:
        DummyVecEnv with mixed opponents.
    """
    env_fns = []
    for opponent_type, ball_speed, count in opponent_mix:
        for _ in range(count):

            def make_fn(ot=opponent_type, bs=ball_speed):
                def _init():
                    env = make_ppo_env(
                        opponent_type=ot,
                        ball_speed=bs,
                        max_score=3,
                        max_steps=5000,
                        hit_reward=hit_reward,
                        tracking_reward=tracking_reward,
                        pressure_scale=pressure_scale,
                        step_penalty=step_penalty,
                        obs_features=obs_features,
                    )
                    return Monitor(env)

                return _init

            env_fns.append(make_fn())

    assert len(env_fns) == n_envs, f"Mix counts ({len(env_fns)}) != n_envs ({n_envs})"
    return DummyVecEnv(env_fns)


def create_eval_env(opponent_type: OpponentType, ball_speed: float) -> gym.Env:
    """Create evaluation environment.

    Note: Stable-Baselines3 warns if training and eval env are different types
    (e.g., SubprocVecEnv vs DummyVecEnv). To avoid noisy warnings and keep
    behavior consistent, we return a VecEnv matching the training VecEnv type.
    """
    raise NotImplementedError("Use create_eval_vec_env() instead")


def create_league_vec_env(
    players: dict,
    n_envs: int = 8,
    humanlike: bool = True,
    hit_reward: float = 0.05,
    tracking_reward: float = 0.01,
    pressure_scale: float = 0.5,
    step_penalty: float = 0.001,
    obs_features: Optional[list] = None,
    league_seed: int = 0,
) -> DummyVecEnv:
    """Create reward-wrapped league environments with frozen opponents."""

    def make_env(index: int):
        def _init():
            env = LeagueEnv(
                players=players,
                humanlike=humanlike,
                league_seed=league_seed + index,
                max_score=3,
                max_steps=5000,
                obs_features=obs_features,
            )
            env = WinFocusedRewardWrapper(
                env,
                point_reward=5.0,
                win_bonus=10.0,
                hit_reward=hit_reward,
                tracking_reward=tracking_reward,
                pressure_scale=pressure_scale,
                step_penalty=step_penalty,
            )
            return Monitor(EpisodeStatsWrapper(env))

        return _init

    return DummyVecEnv([make_env(index) for index in range(n_envs)])


def train_league(
    model: PPO,
    players: dict,
    total_timesteps: int = 200_000,
    snapshot_freq: int = 50_000,
    n_envs: int = 8,
    save_dir: str = "./models_v8/league",
    tensorboard_log: str = "./tensorboard_v8/league",
    learning_rate: float = 1e-5,
    step_penalty: float = 0.002,
    seed: int = 0,
) -> PPO:
    """Fine-tune a student and add frozen snapshots to its opponent league."""
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(tensorboard_log, exist_ok=True)
    train_env = create_league_vec_env(
        players,
        n_envs=n_envs,
        step_penalty=step_penalty,
        obs_features=model.obs_features,
        league_seed=seed,
    )
    model.learning_rate = learning_rate
    model._setup_lr_schedule()
    model.ent_coef = 0.01
    model.set_env(train_env)
    trained = 0
    try:
        while trained < total_timesteps:
            chunk = min(snapshot_freq, total_timesteps - trained)
            model.learn(
                total_timesteps=chunk,
                reset_num_timesteps=False,
                tb_log_name="league",
            )
            trained += chunk
            snapshot_path = os.path.join(save_dir, f"student_{seed}_{trained}")
            model.save(snapshot_path)
            snapshot = PPO.load(snapshot_path, device=model.device)
            train_env.env_method("add_league_player", f"student_{trained}", snapshot)
            print(f"Added league snapshot at {trained:,} steps", flush=True)
    finally:
        train_env.close()
    model.training_method = "league_ppo_v1"
    model.training_seed = seed
    return model


def create_eval_vec_env(
    opponent_type: OpponentType,
    ball_speed: float,
    use_subproc: bool,
    hit_reward: float = 1.0,
    tracking_reward: float = 0.01,
    pressure_scale: float = 0.0,
    step_penalty: float = 0.0,
    obs_features: Optional[list] = None,
) -> "SubprocVecEnv | DummyVecEnv":
    """Create evaluation VecEnv matching the training VecEnv type."""

    def _init() -> gym.Env:
        env = make_ppo_env(
            opponent_type=opponent_type,
            ball_speed=ball_speed,
            max_score=3,
            max_steps=5000,
            hit_reward=hit_reward,
            tracking_reward=tracking_reward,
            pressure_scale=pressure_scale,
            step_penalty=step_penalty,
            obs_features=obs_features,
        )
        return Monitor(env)

    if use_subproc:
        return SubprocVecEnv([_init])
    return DummyVecEnv([_init])


def pretrain_with_expert(
    model: PPO,
    obs_features: Optional[list] = None,
    total_steps: int = 50_000,
    epochs: int = 20,
    batch_size: int = 1024,
    seed: int = 101,
    learning_rate: float = 1e-3,
    dagger_rounds: int = 13,
    dagger_steps: int = 20_000,
    dagger_epochs: int = 10,
    opponent_settings: Optional[list] = None,
    teacher_action: Optional[Callable] = None,
    critical_state_weight: float = 2.0,
) -> dict:
    """Imitate the predictive controller across teacher and student trajectories."""
    import torch

    if total_steps == 0 and dagger_rounds == 0:
        raise ValueError(
            "Pretraining requires teacher steps or at least one DAgger round"
        )
    teacher = teacher_action or (lambda env, paddle: env.expert_action(paddle))

    settings = opponent_settings or [
        (OpponentType.SLOW_AI, 0.6),
        (OpponentType.BEGINNER_AI, 0.7),
        (OpponentType.MEDIUM_AI, 0.8),
        (OpponentType.NORMAL_AI, 0.9),
        (OpponentType.REACTIVE_AI, 1.0),
        (OpponentType.EXPERT_AI, 1.0),
    ]
    envs = [
        PongHeadlessEnv(
            opponent_type=opponent,
            ball_speed_multiplier=ball_speed,
            max_steps=1200,
            obs_features=obs_features,
        )
        for opponent, ball_speed in settings
    ]
    observations = []
    actions = []
    sample_weights = []
    recovery_timers = [0] * len(envs)
    try:
        current = [env.reset(seed=seed + index)[0] for index, env in enumerate(envs)]
        for step in range(total_steps):
            index = step % len(envs)
            env = envs[index]
            obs = current[index]
            action = teacher(env, "player")
            weight = 1.0
            if obs[2] > 0 and obs[0] > 0.65:
                weight *= critical_state_weight
            if recovery_timers[index] > 0:
                weight *= critical_state_weight
            observations.append(obs.copy())
            actions.append(action)
            sample_weights.append(weight)
            previous_opponent_score = env.opponent_score
            obs, _, terminated, truncated, _ = env.step(action)
            if env.opponent_score > previous_opponent_score:
                recovery_timers[index] = 120
            else:
                recovery_timers[index] = max(0, recovery_timers[index] - 1)
            if terminated or truncated:
                obs = env.reset()[0]
                recovery_timers[index] = 0
            current[index] = obs
    finally:
        for env in envs:
            env.close()

    observations_array = np.asarray(observations, dtype=np.float32).reshape(
        -1, model.observation_space.shape[0]
    )
    actions_array = np.asarray(actions, dtype=np.int64)
    sample_weights_array = np.asarray(sample_weights, dtype=np.float32)
    counts = np.bincount(actions_array, minlength=model.action_space.n)

    def training_weights(actions, state_weights):
        if len(actions) == 0:
            return np.asarray([], dtype=np.float32)
        counts = np.bincount(actions, minlength=model.action_space.n)
        class_weights = counts.sum() / np.maximum(counts * len(counts), 1)
        combined = class_weights[actions] * state_weights
        return combined / combined.mean()

    weight_tensor = torch.as_tensor(
        training_weights(actions_array, sample_weights_array),
        dtype=torch.float32,
        device=model.device,
    )
    rng = np.random.default_rng(seed)
    model.policy.set_training_mode(True)
    optimizer = model.policy.optimizer
    previous_lrs = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    last_loss = 0.0

    for _ in range(epochs):
        order = rng.permutation(len(actions_array))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch_obs = torch.as_tensor(
                observations_array[indices], device=model.device
            )
            batch_actions = torch.as_tensor(actions_array[indices], device=model.device)
            _, log_prob, _ = model.policy.evaluate_actions(batch_obs, batch_actions)
            loss = -(weight_tensor[batch_actions] * log_prob).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            optimizer.step()
            last_loss = float(loss.detach().cpu())

    for round_index in range(dagger_rounds):
        student_envs = [
            PongHeadlessEnv(
                opponent_type=opponent,
                ball_speed_multiplier=ball_speed,
                max_steps=1200,
                obs_features=obs_features,
            )
            for opponent, ball_speed in settings
        ]
        student_observations = []
        student_actions = []
        student_weights = []
        recovery_timers = [0] * len(student_envs)
        try:
            current = [
                env.reset(seed=seed + 1000 * (round_index + 1) + index)[0]
                for index, env in enumerate(student_envs)
            ]
            for step in range(dagger_steps):
                index = step % len(student_envs)
                env = student_envs[index]
                obs = current[index]
                teacher_label = teacher(env, "player")
                student_action, _ = model.predict(obs, deterministic=True)
                weight = 1.0
                if obs[2] > 0 and obs[0] > 0.65:
                    weight *= critical_state_weight
                if recovery_timers[index] > 0:
                    weight *= critical_state_weight
                if int(student_action) != teacher_label:
                    weight *= critical_state_weight
                student_observations.append(obs.copy())
                student_actions.append(teacher_label)
                student_weights.append(weight)
                previous_opponent_score = env.opponent_score
                obs, _, terminated, truncated, _ = env.step(int(student_action))
                if env.opponent_score > previous_opponent_score:
                    recovery_timers[index] = 120
                else:
                    recovery_timers[index] = max(0, recovery_timers[index] - 1)
                if terminated or truncated:
                    obs = env.reset()[0]
                    recovery_timers[index] = 0
                current[index] = obs
        finally:
            for env in student_envs:
                env.close()

        observations_array = np.concatenate(
            [observations_array, np.asarray(student_observations, dtype=np.float32)]
        )
        actions_array = np.concatenate(
            [actions_array, np.asarray(student_actions, dtype=np.int64)]
        )
        sample_weights_array = np.concatenate(
            [sample_weights_array, np.asarray(student_weights, dtype=np.float32)]
        )
        counts = np.bincount(actions_array, minlength=model.action_space.n)
        weight_tensor = torch.as_tensor(
            training_weights(actions_array, sample_weights_array),
            dtype=torch.float32,
            device=model.device,
        )
        model.policy.set_training_mode(True)
        for _ in range(dagger_epochs):
            order = rng.permutation(len(actions_array))
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                batch_obs = torch.as_tensor(
                    observations_array[indices], device=model.device
                )
                batch_actions = torch.as_tensor(
                    actions_array[indices], device=model.device
                )
                _, log_prob, _ = model.policy.evaluate_actions(batch_obs, batch_actions)
                loss = -(weight_tensor[batch_actions] * log_prob).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
                optimizer.step()
                last_loss = float(loss.detach().cpu())

    correct = 0
    group_correct = {"incoming": 0, "outgoing": 0, "critical": 0}
    group_totals = {"incoming": 0, "outgoing": 0, "critical": 0}
    predicted_counts = np.zeros(model.action_space.n, dtype=np.int64)
    model.policy.set_training_mode(False)
    with torch.no_grad():
        for start in range(0, len(actions_array), batch_size):
            batch_obs = torch.as_tensor(
                observations_array[start : start + batch_size], device=model.device
            )
            predicted = model.policy.get_distribution(batch_obs).mode()
            batch_actions = torch.as_tensor(
                actions_array[start : start + batch_size], device=model.device
            )
            correct += int((predicted == batch_actions).sum().cpu())
            predicted_counts += np.bincount(
                predicted.cpu().numpy(), minlength=model.action_space.n
            )
            batch_observations = observations_array[start : start + batch_size]
            predicted_np = predicted.cpu().numpy()
            expected_np = batch_actions.cpu().numpy()
            masks = {
                "incoming": batch_observations[:, 2] > 0,
                "outgoing": batch_observations[:, 2] <= 0,
                "critical": sample_weights_array[start : start + batch_size] > 1.0,
            }
            for group, mask in masks.items():
                group_correct[group] += int(
                    (predicted_np[mask] == expected_np[mask]).sum()
                )
                group_totals[group] += int(mask.sum())
    for group, lr in zip(optimizer.param_groups, previous_lrs):
        group["lr"] = lr

    model.obs_features = list(obs_features or [])
    model.physics_version = "seconds-momentum-v1"
    return {
        "steps": len(actions_array),
        "epochs": epochs,
        "dagger_rounds": dagger_rounds,
        "dagger_epochs": dagger_epochs,
        "action_counts": counts.tolist(),
        "predicted_counts": predicted_counts.tolist(),
        "accuracy": correct / len(actions_array),
        "incoming_accuracy": (
            group_correct["incoming"] / group_totals["incoming"]
            if group_totals["incoming"]
            else None
        ),
        "outgoing_accuracy": (
            group_correct["outgoing"] / group_totals["outgoing"]
            if group_totals["outgoing"]
            else None
        ),
        "critical_accuracy": (
            group_correct["critical"] / group_totals["critical"]
            if group_totals["critical"]
            else None
        ),
        "mean_sample_weight": float(sample_weights_array.mean()),
        "teacher": getattr(teacher_action, "__name__", "expert_action"),
        "loss": last_loss,
    }


def train_phase(
    phase: int,
    model: Optional[PPO] = None,
    n_envs: int = 8,
    save_dir: str = "./models/",
    tensorboard_log: str = "./tensorboard/",
    verbose: int = 1,
    max_timesteps_multiplier: float = 5.0,
    imitation_steps: int = 50_000,
    imitation_epochs: int = 20,
) -> Tuple[PPO, bool]:
    """
    Train one phase of the curriculum until win rate target is met.

    Args:
        phase: Phase number (1 through 5)
        model: Existing model to continue training (None for new model)
        n_envs: Number of parallel environments
        save_dir: Directory to save models
        tensorboard_log: TensorBoard log directory
        verbose: Verbosity level
        max_timesteps_multiplier: Max timesteps = base × multiplier (safety cap)
        imitation_steps: Teacher-labelled states used when creating a model
        imitation_epochs: Supervised passes over those states

    Returns:
        Tuple of (trained PPO model, whether target was achieved)
    """
    phase_config = CURRICULUM_PHASES[phase]
    base_timesteps = phase_config["timesteps"]
    max_timesteps = int(base_timesteps * max_timesteps_multiplier)

    print(f"\n{'='*50}")
    print(f"PHASE {phase}: {phase_config['name']}")
    print(f"{'='*50}")
    print(f"  Opponent: {phase_config['opponent_type'].value}")
    print(f"  Ball Speed: {phase_config['ball_speed']}x")
    print(f"  Target: {phase_config['target_win_rate']*100:.0f}% win rate")
    print(f"  LR: {phase_config['learning_rate']}, Entropy: {phase_config['ent_coef']}")
    print(f"  Max steps: {max_timesteps:,}")

    # Extract reward params from phase config
    reward_kwargs = {
        "hit_reward": phase_config.get("hit_reward", 0.0),
        "tracking_reward": phase_config.get("tracking_reward", 0.01),
        "pressure_scale": phase_config.get("pressure_scale", 0.02),
        "step_penalty": phase_config.get("step_penalty", 0.001),
        "obs_features": phase_config.get("obs_features"),
    }

    # Create environments (DummyVecEnv is more stable than SubprocVecEnv)
    use_subproc = False

    if "mixed_opponents" in phase_config:
        # Mixed-opponent training: distribute different opponents across envs
        train_env = create_mixed_vec_env(
            opponent_mix=phase_config["mixed_opponents"],
            n_envs=n_envs,
            **reward_kwargs,
        )
    else:
        train_env = create_vec_env(
            opponent_type=phase_config["opponent_type"],
            ball_speed=phase_config["ball_speed"],
            n_envs=n_envs,
            use_subproc=use_subproc,
            **reward_kwargs,
        )

    eval_env = create_eval_vec_env(
        opponent_type=phase_config["opponent_type"],
        ball_speed=phase_config["ball_speed"],
        use_subproc=use_subproc,
        **reward_kwargs,
    )

    if (
        model is not None
        and model.observation_space.shape != train_env.observation_space.shape
    ):
        train_env.close()
        eval_env.close()
        raise ValueError(
            f"Checkpoint expects {model.observation_space.shape} observations but "
            f"the phase provides {train_env.observation_space.shape}. Start from "
            "phase 1 with the configured paddle-velocity features."
        )

    # Create or update model
    creating_model = model is None
    if creating_model:
        print("Creating new model...")
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=phase_config["learning_rate"],
            n_steps=phase_config.get("n_steps", 2048),
            batch_size=phase_config.get("batch_size", 256),
            n_epochs=phase_config.get("n_epochs", 10),
            gamma=phase_config.get("gamma", 0.995),
            gae_lambda=phase_config.get("gae_lambda", 0.95),
            clip_range=phase_config.get("clip_range", 0.2),
            ent_coef=phase_config["ent_coef"],
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [256, 256]},
            verbose=0,  # Disable table output
            tensorboard_log=tensorboard_log,
            device="auto",
        )
    else:
        print("Loading model from previous phase...")
        # Update hyperparameters for this phase (LR/entropy decay)
        # Assigning model.learning_rate alone has NO effect: Stable-Baselines3
        # builds self.lr_schedule once inside _setup_model(), and
        # _update_learning_rate() reads that schedule, not the attribute.
        # Rebuilding the schedule makes the new rate reach the optimizer,
        # because PPO.train() calls _update_learning_rate(self.policy.optimizer)
        # at the start of every update phase.
        model.learning_rate = phase_config["learning_rate"]
        model._setup_lr_schedule()
        model.ent_coef = phase_config["ent_coef"]
        model.set_env(train_env)

    model.obs_features = list(reward_kwargs["obs_features"] or [])
    model.physics_version = "seconds-momentum-v1"
    if creating_model and imitation_steps > 0:
        print(f"Warm-starting from {imitation_steps:,} teacher-labelled steps...")
        imitation = pretrain_with_expert(
            model,
            obs_features=reward_kwargs["obs_features"],
            total_steps=imitation_steps,
            epochs=imitation_epochs,
        )
        print(
            f"  Imitation loss {imitation['loss']:.4f}, "
            f"accuracy {imitation['accuracy']*100:.1f}%; "
            f"teacher actions {imitation['action_counts']}"
        )

    # Training state
    start_time = time.time()
    total_timesteps_trained = 0
    target_achieved = False
    regression_detected = False
    consecutive_target_hits = 0
    REQUIRED_CONSECUTIVE_HITS = 2  # Need to hit target 2 times in a row for early exit

    print(
        f"\nTraining until {phase_config['target_win_rate']*100:.0f}% win rate "
        f"(stable x{REQUIRED_CONSECUTIVE_HITS}) or {max_timesteps:,} steps max\n"
    )

    chunk_size = base_timesteps
    chunk_num = 0

    try:
        while total_timesteps_trained < max_timesteps and not target_achieved:
            chunk_num += 1
            remaining = max_timesteps - total_timesteps_trained
            this_chunk = min(chunk_size, remaining)

            print(f"--- Chunk {chunk_num} ({this_chunk:,} steps) ---")

            # Create callbacks (minimal, quiet)
            curriculum_callback = CurriculumCallback(
                phase=phase,
                target_win_rate=phase_config["target_win_rate"],
                log_freq=10000,
            )

            checkpoint_callback = CheckpointCallback(
                save_freq=50000,
                save_path=save_dir,
                name_prefix=f"ppo_phase{phase}",
                verbose=0,
            )

            # Silent eval callback - just saves best model
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=os.path.join(save_dir, f"best_phase{phase}"),
                log_path=os.path.join(save_dir, "logs"),
                eval_freq=25000,
                n_eval_episodes=20,
                deterministic=True,
                verbose=0,  # No output
            )

            win_rate_callback = WinRateLoggingCallback()

            # Check more frequently in later phases to catch regression early
            regression_freq = 50000 if phase <= 3 else 25000
            regression_callback = RegressionDetectionCallback(
                check_freq=regression_freq,
                min_slow_ai_wr=0.50,
                n_eval_episodes=10,
                phase=phase,
                obs_features=phase_config.get("obs_features"),
            )

            callbacks = CallbackList(
                [
                    curriculum_callback,
                    checkpoint_callback,
                    eval_callback,
                    win_rate_callback,
                    regression_callback,
                ]
            )

            # Train this chunk
            model.learn(
                total_timesteps=this_chunk,
                callback=callbacks,
                reset_num_timesteps=False,
                tb_log_name=f"phase{phase}",
            )

            total_timesteps_trained += this_chunk

            # Check if regression callback halted training
            if regression_callback.regression_detected:
                regression_detected = True
                print("  Halting phase due to regression.")
                break

            # Promotion uses the greedy actions used during playback, completed
            # games only, and a reproducible set of 100 launch sequences.
            eval_results = evaluate_model(
                model,
                phase_config.get("evaluation_opponent", phase_config["opponent_type"]),
                ball_speed=phase_config["ball_speed"],
                max_steps=5000,
                n_episodes=100,
                deterministic=True,
                verbose=False,
                obs_features=phase_config.get("obs_features"),
                seed=810000 + phase * 1000,
            )
            current_win_rate = eval_results["win_rate"]
            target_rate = phase_config["target_win_rate"]

            # Clean single-line evaluation result
            pct = total_timesteps_trained / max_timesteps * 100
            record = (
                f"{eval_results['wins']}W-{eval_results['losses']}L"
                f"-{eval_results['draws']}D, "
                f"{eval_results['unfinished']} unfinished"
            )

            if current_win_rate >= target_rate:
                consecutive_target_hits += 1
                status = f"✓ ({consecutive_target_hits}/{REQUIRED_CONSECUTIVE_HITS})"

                if consecutive_target_hits >= REQUIRED_CONSECUTIVE_HITS:
                    target_achieved = True
                    print(
                        f"\nEval: {current_win_rate*100:.0f}% win ({record}) {status}"
                    )
                    print(
                        f"\n✅ TARGET ACHIEVED after {total_timesteps_trained:,} steps"
                    )
                else:
                    print(f"Eval: {current_win_rate*100:.0f}% win ({record}) {status}")
            else:
                if consecutive_target_hits > 0:
                    status = "✗ reset"
                else:
                    status = ""
                consecutive_target_hits = 0
                print(
                    f"Eval: {current_win_rate*100:.0f}% win ({record}) [{pct:.0f}% of max] {status}"
                )

    except KeyboardInterrupt:
        print("\n\n⏹️  Training interrupted by user")

    elapsed = time.time() - start_time

    # Final evaluation uses the same completed-game, greedy gate as the chunks.
    if not target_achieved and not regression_detected:
        print(f"\nFinal evaluation for Phase {phase}...")
        final_eval = evaluate_model(
            model,
            phase_config.get("evaluation_opponent", phase_config["opponent_type"]),
            ball_speed=phase_config["ball_speed"],
            max_steps=5000,
            n_episodes=100,
            deterministic=True,
            verbose=False,
            obs_features=phase_config.get("obs_features"),
            seed=810000 + phase * 1000,
        )
        final_win_rate = final_eval["win_rate"]
        target_rate = phase_config["target_win_rate"]

        if final_win_rate >= target_rate:
            target_achieved = True
            print(
                f"  ✅ Final: {final_win_rate*100:.0f}% win rate >= {target_rate*100:.0f}% target"
            )
        else:
            print(
                f"  Final: {final_win_rate*100:.0f}% win rate < {target_rate*100:.0f}% target"
            )

    # Clean phase summary
    print(
        f"\nPhase {phase} complete: {elapsed/60:.1f} min, {total_timesteps_trained:,} steps"
    )
    if not target_achieved:
        print(f"  Note: Target not achieved")

    # Save phase model
    phase_model_path = os.path.join(save_dir, f"ppo_phase{phase}_final")
    model.save(phase_model_path)
    print(f"  Saved: {phase_model_path}.zip")

    # Cleanup
    train_env.close()
    eval_env.close()

    return model, target_achieved


def evaluate_model(
    model: PPO,
    opponent_type: OpponentType,
    ball_speed: float = 1.0,
    max_score: int = 3,
    max_steps: int = 5000,
    n_episodes: int = 20,
    deterministic: bool = True,
    verbose: bool = True,
    obs_features: Optional[list] = None,
    seed: Optional[int] = None,
) -> dict:
    """
    Evaluate model against specified opponent.

    Args:
        model: Trained PPO model
        opponent_type: Type of opponent to evaluate against
        ball_speed: Ball speed multiplier
        max_score: Points needed to win
        max_steps: Max steps per episode
        n_episodes: Number of evaluation episodes
        deterministic: Use greedy actions, matching interactive playback.
        verbose: Print per-episode results
        obs_features: Additional observation features used during training
        seed: Optional first seed for reproducible launch sequences

    Returns:
        Dictionary with evaluation results
    """
    env = PongHeadlessEnv(
        opponent_type=opponent_type,
        ball_speed_multiplier=ball_speed,
        max_score=max_score,
        max_steps=max_steps,
        obs_features=obs_features,
    )

    wins = 0
    losses = 0
    draws = 0
    completed = 0
    leading = 0
    trailing = 0
    total_score_diff = 0
    metrics = EpisodeMetrics()

    for ep in range(n_episodes):
        obs, info = env.reset(seed=None if seed is None else seed + ep)
        metrics.start_episode(info)
        done = False
        terminated = False

        while not done:
            started = time.perf_counter_ns()
            action, _ = model.predict(obs, deterministic=deterministic)
            latency_ms = (time.perf_counter_ns() - started) / 1_000_000
            obs, _, terminated, truncated, info = env.step(action)
            metrics.record_step(info, latency_ms)
            done = terminated or truncated

        player_score = info.get("player_score", 0)
        opponent_score = info.get("opponent_score", 0)

        if terminated:
            completed += 1
            if player_score > opponent_score:
                wins += 1
            else:
                losses += 1
        elif player_score > opponent_score:
            leading += 1
        elif opponent_score > player_score:
            trailing += 1
        else:
            draws += 1

        total_score_diff += player_score - opponent_score

        if verbose:
            if not terminated and player_score > opponent_score:
                result = "LEAD"
            elif not terminated and opponent_score > player_score:
                result = "BEHIND"
            elif player_score > opponent_score:
                result = "WIN"
            elif opponent_score > player_score:
                result = "LOSS"
            else:
                result = "DRAW"
            tag = "" if terminated else "  [unfinished]"
            print(
                f"  Episode {ep+1}/{n_episodes}: {result} ({player_score}-{opponent_score}){tag}"
            )

    env.close()

    return {
        **metrics.summary(),
        "opponent": opponent_type.value,
        "ball_speed": ball_speed,
        "max_score": max_score,
        "max_steps": max_steps,
        "n_episodes": n_episodes,
        "deterministic": deterministic,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "unfinished": n_episodes - completed,
        "leading": leading,
        "trailing": trailing,
        "win_rate": wins / n_episodes,
        "decided_win_rate": (wins / completed) if completed else None,
        "unfinished_rate": (n_episodes - completed) / n_episodes,
        "avg_score_diff": total_score_diff / n_episodes,
    }


def run_full_curriculum(
    start_phase: int = 1,
    n_envs: int = 8,
    save_dir: str = "./models/",
    tensorboard_log: str = "./tensorboard/",
    require_target: bool = True,
    imitation_steps: int = 50_000,
    imitation_epochs: int = 20,
) -> PPO:
    """
    Run the full 5-phase curriculum.

    Each phase must achieve its win rate target before advancing to the next.
    If a phase fails to meet its target (after max timesteps), training stops.

    Args:
        start_phase: Phase to start from (1 through 5)
        n_envs: Number of parallel environments
        save_dir: Directory to save models
        tensorboard_log: TensorBoard log directory
        require_target: If True, must achieve target to advance (default: True)
        imitation_steps: Teacher-labelled states used when starting from scratch
        imitation_epochs: Supervised passes over those states

    Returns:
        Final trained model
    """
    print("\n" + "=" * 50)
    print("PONG PPO CURRICULUM TRAINING")
    print("=" * 50)
    for phase_num, config in CURRICULUM_PHASES.items():
        marker = ">" if phase_num == start_phase else " "
        print(
            f" {marker} Phase {phase_num}: {config['name']} "
            f"({config['target_win_rate']*100:.0f}% target)"
        )

    if require_target:
        print("\nGated: must achieve target to advance")

    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(tensorboard_log, exist_ok=True)

    model = None

    # Check for existing model to resume from
    if start_phase > 1:
        prev_phase = start_phase - 1
        prev_model_path = os.path.join(save_dir, f"ppo_phase{prev_phase}_final.zip")
        if os.path.exists(prev_model_path):
            print(f"Loading model from Phase {prev_phase}: {prev_model_path}")
            model = PPO.load(prev_model_path)

    total_start = time.time()
    final_phase_completed = 0

    for phase in range(start_phase, NUM_PHASES + 1):
        model, target_achieved = train_phase(
            phase=phase,
            model=model,
            n_envs=n_envs,
            save_dir=save_dir,
            tensorboard_log=tensorboard_log,
            imitation_steps=imitation_steps,
            imitation_epochs=imitation_epochs,
        )

        final_phase_completed = phase

        # Gate: don't advance if target not achieved
        if require_target and not target_achieved:
            print(f"\n{'='*50}")
            print(f"STOPPED AT PHASE {phase}")
            print(f"Target not achieved after max steps.")
            print(f"{'='*50}")
            break

    total_time = time.time() - total_start

    print(f"\n{'='*50}")
    if final_phase_completed == NUM_PHASES:
        print(f"CURRICULUM COMPLETE")
    else:
        print(f"TRAINING ENDED (Phase {final_phase_completed})")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"{'='*50}")

    # Final evaluation - compact format
    print("\nFINAL RESULTS:")
    final_obs_features = CURRICULUM_PHASES[final_phase_completed].get("obs_features")
    for opponent, ball_speed in [
        (OpponentType.SLOW_AI, 0.6),
        (OpponentType.BEGINNER_AI, 0.7),
        (OpponentType.MEDIUM_AI, 0.8),
        (OpponentType.NORMAL_AI, 0.9),
        (OpponentType.REACTIVE_AI, 1.0),
        (OpponentType.MASTER_AI, 1.0),
        (OpponentType.EXPERT_AI, 1.0),
    ]:
        results = evaluate_model(
            model,
            opponent,
            ball_speed=ball_speed,
            n_episodes=20,
            deterministic=True,
            verbose=False,
            obs_features=final_obs_features,
            seed=920000,
        )
        print(
            f"  vs {opponent.value}: {results['win_rate']*100:.0f}% "
            f"({results['wins']}W-{results['losses']}L-{results['draws']}D, "
            f"{results['unfinished']} unfinished)"
        )

    # Save final model
    final_path = os.path.join(save_dir, "ppo_final")
    model.save(final_path)
    print(f"\nSaved: {final_path}.zip")

    return model


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train Pong agent with PPO and 5-phase curriculum"
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Starting phase (1=Easy, 2=Beginner, 3=Medium, 4=Competitive, 5=Master)",
    )
    parser.add_argument(
        "--single-phase",
        action="store_true",
        help="Train only the specified phase, don't continue to subsequent phases",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=8,
        help="Number of parallel environments (default: 8)",
    )
    parser.add_argument(
        "--imitation-steps",
        type=int,
        default=50_000,
        help="Teacher-labelled steps used to warm-start a new model (0 disables)",
    )
    parser.add_argument(
        "--imitation-epochs",
        type=int,
        default=20,
        help="Supervised passes over the teacher-labelled states",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./models/",
        help="Directory to save models",
    )
    parser.add_argument(
        "--tensorboard",
        type=str,
        default="./tensorboard/",
        help="TensorBoard log directory",
    )
    parser.add_argument(
        "--evaluate",
        type=str,
        default=None,
        help="Path to model to evaluate (skip training)",
    )
    parser.add_argument(
        "--overrides",
        type=str,
        default=None,
        help="Path to a coach overrides JSON file (merged into CURRICULUM_PHASES)",
    )
    parser.add_argument(
        "--obs-features",
        nargs="+",
        choices=SUPPORTED_OBS_FEATURES,
        default=[],
        help="Observation features for --evaluate (training uses its phase config)",
    )

    args = parser.parse_args()

    # Coach overrides: merge into the curriculum before anything reads it
    if args.overrides:
        with open(args.overrides) as f:
            overrides = json.load(f)
        changes = apply_overrides(overrides)
        print(f"Applied coach overrides from {args.overrides}:")
        if changes:
            for line in changes:
                print(f"  {line}")
        else:
            print("  (no effective changes)")
        if any("obs_features" in line for line in changes):
            print(
                "  ⚠️  obs_features changed the observation shape: "
                "models from earlier phases are not compatible; start from "
                "phase 1 to create a fresh model."
            )

    # Evaluation mode
    if args.evaluate:
        print(f"Evaluating model: {args.evaluate}")
        model = load_player(args.evaluate)
        eval_obs_features = args.obs_features or getattr(model, "obs_features", [])

        for opponent in [
            OpponentType.SLOW_AI,
            OpponentType.BEGINNER_AI,
            OpponentType.NORMAL_AI,
            OpponentType.REACTIVE_AI,
            OpponentType.MASTER_AI,
            OpponentType.EXPERT_AI,
        ]:
            print(f"\nvs {opponent.value}:")
            results = evaluate_model(
                model,
                opponent,
                n_episodes=20,
                obs_features=eval_obs_features,
                seed=920000,
            )
            print(f"  Win Rate: {results['win_rate']*100:.1f}%")

        return

    # Training mode
    if args.single_phase:
        print(f"Training single phase: Phase {args.phase}")

        # Try to load previous phase model if not phase 1
        model = None
        if args.phase > 1:
            prev_path = os.path.join(
                args.save_dir, f"ppo_phase{args.phase-1}_final.zip"
            )
            if os.path.exists(prev_path):
                model = PPO.load(prev_path)
                print(f"Loaded model from: {prev_path}")

        model, target_achieved = train_phase(
            phase=args.phase,
            model=model,
            n_envs=args.envs,
            save_dir=args.save_dir,
            tensorboard_log=args.tensorboard,
            imitation_steps=args.imitation_steps,
            imitation_epochs=args.imitation_epochs,
        )

        if target_achieved:
            print(f"\n✅ Phase {args.phase} target achieved!")
        else:
            print(f"\n⚠️  Phase {args.phase} target NOT achieved")
    else:
        # Full curriculum
        run_full_curriculum(
            start_phase=args.phase,
            n_envs=args.envs,
            save_dir=args.save_dir,
            tensorboard_log=args.tensorboard,
            imitation_steps=args.imitation_steps,
            imitation_epochs=args.imitation_epochs,
        )


if __name__ == "__main__":
    main()
