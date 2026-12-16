"""
Gymnasium wrappers for Pong environment.

Provides reward shaping wrappers for different training objectives.
"""

import gymnasium as gym
import numpy as np
from typing import TYPE_CHECKING, Tuple, Dict, Any, Union

from pong.game.physics import predict_intercept
from pong.game.planner import estimate_opponent_miss_margin

if TYPE_CHECKING:
    from pong.env.pong_headless import OpponentType


class WinFocusedRewardWrapper(gym.Wrapper):
    """
    Reward wrapper focused on WINNING, not rallying.

    Offensive reward (paid ONCE, when the player returns the ball):
    - Pressure reward: rewards the opponent speed required to reach the return

    Defensive rewards (when the ball moves toward the player):
    - Tracking reward: rewards reducing predicted interception error

    Sparse rewards (on events):
    - +5 for scoring a point
    - -5 for opponent scoring
    - +10 bonus for winning the game
    - -10 penalty for losing the game

    Step penalty encourages faster games.
    Hit reward is DISABLED by default to prevent rally-based learning.
    """

    def __init__(
        self,
        env: gym.Env,
        point_reward: float = 5.0,  # Reward for scoring
        win_bonus: float = 10.0,  # Bonus for winning
        hit_reward: float = 0.0,  # DISABLED by default - prevents rally learning
        tracking_reward: float = 0.01,  # Tracking when ball approaches
        step_penalty: float = 0.0,  # No step penalty
        pressure_scale: float = 0.0,  # Disable pressure (simpler learning)
    ):
        """
        Initialize the reward wrapper.

        Args:
            env: The base Pong environment to wrap
            point_reward: Reward for scoring a point
            win_bonus: Bonus reward for winning the game
            hit_reward: Reward for hitting the ball (0 by default)
            tracking_reward: Scale for predicted interception-error reduction
            step_penalty: Per-step penalty to encourage faster games
            pressure_scale: Max reward for putting opponent under pressure
        """
        super().__init__(env)

        self.point_reward = point_reward
        self.win_bonus = win_bonus
        self.hit_reward = hit_reward
        self.tracking_reward = tracking_reward
        self.step_penalty = step_penalty
        self.pressure_scale = pressure_scale

        self._prev_player_score = 0
        self._prev_opponent_score = 0
        self._prev_hits = 0
        self._prev_tracking_error = None

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and tracking state."""
        obs, info = self.env.reset(**kwargs)

        self._prev_player_score = 0
        self._prev_opponent_score = 0
        self._prev_hits = info.get("hits", 0)
        self._prev_tracking_error = None

        return obs, info

    def _player_intercept_error(self):
        env = self.unwrapped
        c = env.config
        if env.ball_vx <= 0.1:
            return None
        target_x = env.player_x - c.paddle_width / 2 - c.ball_size / 2
        predicted_y, _ = predict_intercept(
            env.ball_x,
            env.ball_y,
            env.ball_vx,
            env.ball_vy,
            target_x,
            c.offset + c.ball_size / 2,
            c.screen_height - c.offset - c.ball_size / 2,
        )
        return abs(env.player_y - predicted_y) / c.screen_height

    def _shot_pressure(self) -> float:
        env = self.unwrapped
        c = env.config
        target_x = env.opponent_x + c.paddle_width / 2 + c.ball_size / 2
        predicted_y, arrival_time = predict_intercept(
            env.ball_x,
            env.ball_y,
            env.ball_vx,
            env.ball_vy,
            target_x,
            c.offset + c.ball_size / 2,
            c.screen_height - c.offset - c.ball_size / 2,
        )
        if not np.isfinite(arrival_time) or arrival_time <= 0.0:
            return 0.0
        paddle_reach = (c.paddle_height + c.ball_size) / 2
        distance = max(0.0, abs(predicted_y - env.opponent_y) - paddle_reach)
        speed_multiplier, _ = env._get_opponent_config()
        opponent_speed = c.base_paddle_speed * speed_multiplier
        required_speed = distance / arrival_time
        speed_pressure = float(np.clip(required_speed / opponent_speed, 0.0, 1.0))
        miss_margin = estimate_opponent_miss_margin(env)
        miss_pressure = float(np.clip(miss_margin / (c.screen_height * 0.1), 0.0, 1.0))
        return max(speed_pressure, miss_pressure)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step and compute reward with offensive focus."""
        obs, _, terminated, truncated, info = self.env.step(action)

        player_score = info.get("player_score", 0)
        opponent_score = info.get("opponent_score", 0)
        scored_this_step = (
            player_score > self._prev_player_score
            or opponent_score > self._prev_opponent_score
        )
        reward = 0.0

        if obs[2] > 0 and not scored_this_step:
            tracking_error = self._player_intercept_error()
            if self._prev_tracking_error is not None and tracking_error is not None:
                error_reduction = self._prev_tracking_error - tracking_error
                reward += (
                    self.tracking_reward
                    * error_reduction
                    / self.unwrapped.config.time_step
                )
            self._prev_tracking_error = tracking_error
        else:
            self._prev_tracking_error = None

        hits = info.get("hits", 0)
        if hits > self._prev_hits:
            reward += self.hit_reward
            if self.pressure_scale > 0 and not scored_this_step:
                reward += self.pressure_scale * self._shot_pressure()

        # === SPARSE REWARDS (on events) ===

        if player_score > self._prev_player_score:
            reward += self.point_reward

        if opponent_score > self._prev_opponent_score:
            reward -= self.point_reward

        # Game end bonuses
        if terminated:
            if player_score > opponent_score:
                reward += self.win_bonus
            elif opponent_score > player_score:
                reward -= self.win_bonus

        # Step penalty (encourages faster games)
        reward -= self.step_penalty

        self._prev_player_score = player_score
        self._prev_opponent_score = opponent_score
        self._prev_hits = hits

        return obs, reward, terminated, truncated, info


class NormalizedRewardWrapper(gym.Wrapper):
    """
    Wrapper that normalizes rewards to a consistent scale.

    Useful for stabilizing PPO training when reward magnitudes vary.
    """

    def __init__(self, env: gym.Env, scale: float = 0.1):
        """
        Initialize normalized reward wrapper.

        Args:
            env: Environment to wrap
            scale: Multiplier for all rewards
        """
        super().__init__(env)
        self.scale = scale

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take step and scale reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward * self.scale, terminated, truncated, info


class EpisodeStatsWrapper(gym.Wrapper):
    """
    Wrapper that tracks episode statistics for logging.

    Adds detailed stats to the info dict at episode end.
    """

    def __init__(self, env: gym.Env):
        """Initialize stats tracking wrapper."""
        super().__init__(env)
        self._episode_reward = 0.0
        self._episode_length = 0
        self._points_scored = 0
        self._points_lost = 0

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and stats."""
        obs, info = self.env.reset(**kwargs)
        self._episode_reward = 0.0
        self._episode_length = 0
        self._points_scored = 0
        self._points_lost = 0
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Track stats on each step."""
        obs, reward, terminated, truncated, info = self.env.step(action)

        self._episode_reward += reward
        self._episode_length += 1

        # Track scoring (based on info from environment)
        player_score = info.get("player_score", 0)
        opponent_score = info.get("opponent_score", 0)

        if player_score > self._points_scored:
            self._points_scored = player_score
        if opponent_score > self._points_lost:
            self._points_lost = opponent_score

        # Add stats to info on episode end
        if terminated or truncated:
            info["episode_stats"] = {
                "reward": self._episode_reward,
                "length": self._episode_length,
                "points_scored": self._points_scored,
                "points_lost": self._points_lost,
                "won": terminated and player_score > opponent_score,
                "finished": terminated,
                "leading": not terminated and player_score > opponent_score,
            }

        return obs, reward, terminated, truncated, info


def make_ppo_env(
    opponent_type: Union[str, "OpponentType"] = "normal_ai",
    ball_speed: float = 1.0,
    max_score: int = 3,
    max_steps: int = 10000,
    point_reward: float = 5.0,
    win_bonus: float = 10.0,
    hit_reward: float = 0.0,
    pressure_scale: float = 0.02,
    step_penalty: float = 0.001,
) -> gym.Env:
    """
    Create a Pong environment configured for PPO training.

    Uses offensive pressure shaping + sparse rewards for winning.
    Hit rewards are disabled by default to prevent rally-based learning.

    Args:
        opponent_type: Type of opponent AI
        ball_speed: Ball speed multiplier
        max_score: Points needed to win
        max_steps: Maximum steps per episode
        point_reward: Reward per point scored
        win_bonus: Bonus for winning game
        hit_reward: Reward for hitting ball (0 by default)
        pressure_scale: Reward for pressuring opponent
        step_penalty: Per-step penalty

    Returns:
        Wrapped Pong environment
    """
    from pong.env.pong_headless import PongHeadlessEnv, OpponentType

    # Map string to OpponentType
    opponent_mapping = {
        "slow_ai": OpponentType.SLOW_AI,
        "beginner_ai": OpponentType.BEGINNER_AI,
        "medium_ai": OpponentType.MEDIUM_AI,
        "normal_ai": OpponentType.NORMAL_AI,
        "reactive_ai": OpponentType.REACTIVE_AI,
        "expert_ai": OpponentType.EXPERT_AI,
        "master_ai": OpponentType.MASTER_AI,
        "agent": OpponentType.AGENT,
    }

    if isinstance(opponent_type, OpponentType):
        opp_type = opponent_type
    else:
        opp_type = opponent_mapping.get(opponent_type.lower(), OpponentType.NORMAL_AI)

    # Create base environment
    env = PongHeadlessEnv(
        ball_speed_multiplier=ball_speed,
        opponent_type=opp_type,
        max_score=max_score,
        max_steps=max_steps,
    )

    # Apply reward wrapper with offensive focus
    env = WinFocusedRewardWrapper(
        env,
        point_reward=point_reward,
        win_bonus=win_bonus,
        hit_reward=hit_reward,
        tracking_reward=0.01,
        step_penalty=step_penalty,
        pressure_scale=pressure_scale,
    )

    # Add episode stats tracking
    env = EpisodeStatsWrapper(env)

    return env
