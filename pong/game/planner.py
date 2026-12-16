"""Event-driven Pong shot planning using the shared game physics."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from pong.game.physics import (
    advance_paddle,
    bounce_velocity,
    paddle_tracking_direction,
    predict_intercept,
)


@dataclass(frozen=True)
class ShotPlan:
    target_y: float
    intercept_y: float
    paddle_velocity: float
    opponent_arrival_y: float
    opponent_miss_margin: float
    defensive_miss_margin: float
    score: float


def _integrate_extreme(
    position: float,
    velocity: float,
    direction: int,
    duration: float,
    max_speed: float,
    acceleration: float,
    deceleration: float,
) -> float:
    if duration <= 0.0:
        return position
    target_velocity = direction * max_speed
    rate = deceleration if velocity * direction < 0.0 else acceleration
    time_to_target = (target_velocity - velocity) / rate
    if time_to_target <= 0.0:
        return position + target_velocity * duration
    active_time = min(duration, time_to_target)
    signed_acceleration = direction * rate
    next_position = (
        position
        + velocity * active_time
        + 0.5 * signed_acceleration * active_time * active_time
    )
    next_velocity = velocity + signed_acceleration * active_time
    remaining = duration - active_time
    return next_position + next_velocity * remaining


def reachable_envelope(
    position: float,
    velocity: float,
    duration: float,
    minimum: float,
    maximum: float,
    max_speed: float,
    acceleration: float,
    deceleration: float,
) -> Tuple[float, float]:
    """Estimate the reachable paddle-center interval at a future time."""
    lower = _integrate_extreme(
        position, velocity, -1, duration, max_speed, acceleration, deceleration
    )
    upper = _integrate_extreme(
        position, velocity, 1, duration, max_speed, acceleration, deceleration
    )
    return (
        float(np.clip(min(lower, upper), minimum, maximum)),
        float(np.clip(max(lower, upper), minimum, maximum)),
    )


def _tracking_arrival(
    position: float,
    velocity: float,
    target: float,
    duration: float,
    minimum: float,
    maximum: float,
    max_speed: float,
    acceleration: float,
    deceleration: float,
    dt: float,
) -> Tuple[float, float]:
    elapsed = 0.0
    while elapsed < duration - 1e-9:
        step = min(dt, duration - elapsed)
        direction = paddle_tracking_direction(
            position, velocity, target, deceleration, dead_zone=1.0
        )
        position, velocity = advance_paddle(
            position,
            velocity,
            direction,
            minimum,
            maximum,
            max_speed,
            acceleration,
            deceleration,
            step,
        )
        elapsed += step
    return position, velocity


def _outside_distance(value: float, lower: float, upper: float, margin: float) -> float:
    return max(lower - margin - value, value - upper - margin, 0.0)


def _motion(env, paddle: str) -> Tuple[float, float, float, float]:
    c = env.config
    if paddle == "opponent":
        multiplier, dead_zone = env._get_opponent_config()
        return (
            c.base_paddle_speed * multiplier,
            c.paddle_acceleration * multiplier,
            c.paddle_deceleration * multiplier,
            dead_zone,
        )
    return c.base_paddle_speed, c.paddle_acceleration, c.paddle_deceleration, 1.0


def _state(env, paddle: str) -> Tuple[float, float, float, float]:
    c = env.config
    if paddle == "player":
        return (
            env.player_y,
            env._player_vy,
            env.player_x - c.paddle_width / 2 - c.ball_size / 2,
            c.base_paddle_speed,
        )
    return (
        env.opponent_y,
        env._opponent_vy,
        env.opponent_x + c.paddle_width / 2 + c.ball_size / 2,
        c.base_paddle_speed,
    )


def estimate_opponent_miss_margin(env, paddle: str = "player") -> float:
    """Estimate how far the current outgoing shot lands outside defensive reach."""
    if paddle not in ("player", "opponent"):
        raise ValueError("paddle must be 'player' or 'opponent'")
    is_player = paddle == "player"
    if (env.ball_vx < 0) != is_player:
        return 0.0
    other = "opponent" if is_player else "player"
    _, _, other_plane, _ = _state(env, other)
    other_position, other_velocity = (
        (env.opponent_y, env._opponent_vy)
        if other == "opponent"
        else (env.player_y, env._player_vy)
    )
    c = env.config
    predicted_y, arrival_time = predict_intercept(
        env.ball_x,
        env.ball_y,
        env.ball_vx,
        env.ball_vy,
        other_plane,
        c.offset + c.ball_size / 2,
        c.screen_height - c.offset - c.ball_size / 2,
    )
    if not np.isfinite(arrival_time) or arrival_time <= 0.0:
        return 0.0
    if other == "opponent" and env.opponent_type.name == "MASTER_AI":
        arrival_time = max(
            0.0, arrival_time - c.master_reaction_delay_steps * c.time_step
        )
    max_speed, acceleration, deceleration, dead_zone = _motion(env, other)
    half_paddle = c.paddle_height / 2
    envelope = reachable_envelope(
        other_position,
        other_velocity,
        arrival_time,
        c.offset + half_paddle,
        c.screen_height - c.offset - half_paddle,
        max_speed,
        acceleration,
        deceleration,
    )
    return _outside_distance(
        predicted_y,
        envelope[0],
        envelope[1],
        half_paddle + c.ball_size / 2 + dead_zone,
    )


def plan_shot(
    env, paddle: str = "player", time_penalty: float = 0.0
) -> Optional[ShotPlan]:
    """Choose a reachable return by simulating attack and counter-attack."""
    if paddle not in ("player", "opponent"):
        raise ValueError("paddle must be 'player' or 'opponent'")
    c = env.config
    is_player = paddle == "player"
    if (env.ball_vx > 0) != is_player:
        return None

    other = "opponent" if is_player else "player"
    position, velocity, own_plane, own_max_speed = _state(env, paddle)
    other_position, other_velocity, other_plane, other_max_speed = _state(env, other)
    own_max_speed, own_acceleration, own_deceleration, _ = _motion(env, paddle)
    other_max_speed, other_acceleration, other_deceleration, other_dead_zone = _motion(
        env, other
    )
    direction = -1 if is_player else 1
    radius = c.ball_size / 2
    half_paddle = c.paddle_height / 2
    minimum = c.offset + half_paddle
    maximum = c.screen_height - c.offset - half_paddle
    wall_minimum = c.offset + radius
    wall_maximum = c.screen_height - c.offset - radius
    intercept_y, arrival_time = predict_intercept(
        env.ball_x,
        env.ball_y,
        env.ball_vx,
        env.ball_vy,
        own_plane,
        wall_minimum,
        wall_maximum,
    )
    if not np.isfinite(arrival_time) or arrival_time <= 0.0:
        return None

    own_envelope = reachable_envelope(
        position,
        velocity,
        arrival_time,
        minimum,
        maximum,
        own_max_speed,
        own_acceleration,
        own_deceleration,
    )
    best = None
    for offset in np.linspace(-0.9, 0.9, 19):
        target_y = float(np.clip(intercept_y - offset * half_paddle, minimum, maximum))
        if not own_envelope[0] - 1.0 <= target_y <= own_envelope[1] + 1.0:
            continue
        contact_y, contact_velocity = _tracking_arrival(
            position,
            velocity,
            target_y,
            arrival_time,
            minimum,
            maximum,
            own_max_speed,
            own_acceleration,
            own_deceleration,
            c.time_step,
        )
        hit_offset = (intercept_y - contact_y) / (half_paddle + radius)
        outgoing_vx, outgoing_vy = bounce_velocity(
            env.ball_vx,
            env.ball_vy,
            hit_offset,
            direction,
            contact_velocity,
            own_max_speed,
            c.ball_accel_per_hit,
            c.base_ball_speed * env.ball_speed_multiplier * c.ball_max_speed_mult,
            c.max_bounce_angle,
            c.paddle_spin_angle,
            c.incoming_tangent_retention,
        )
        opponent_y, opponent_time = predict_intercept(
            own_plane,
            intercept_y,
            outgoing_vx,
            outgoing_vy,
            other_plane,
            wall_minimum,
            wall_maximum,
        )
        if not np.isfinite(opponent_time) or opponent_time <= 0.0:
            continue
        opponent_envelope = reachable_envelope(
            other_position,
            other_velocity,
            opponent_time,
            minimum,
            maximum,
            other_max_speed,
            other_acceleration,
            other_deceleration,
        )
        opponent_miss = _outside_distance(
            opponent_y,
            opponent_envelope[0],
            opponent_envelope[1],
            half_paddle + radius + other_dead_zone,
        )

        if opponent_miss > 0.0:
            candidate = ShotPlan(
                target_y=target_y,
                intercept_y=intercept_y,
                paddle_velocity=contact_velocity,
                opponent_arrival_y=opponent_y,
                opponent_miss_margin=opponent_miss,
                defensive_miss_margin=0.0,
                score=(
                    2.0
                    + 10.0 * opponent_miss / c.screen_height
                    - time_penalty * opponent_time
                    - 0.05 * abs(contact_y - position) / c.screen_height
                    - 0.02 * abs(offset)
                ),
            )
            if best is None or candidate.score > best.score:
                best = candidate
            continue

        defensive_miss = 0.0
        for counter_offset in (-0.85, 0.85):
            counter_target = float(
                np.clip(
                    opponent_y - counter_offset * half_paddle,
                    opponent_envelope[0],
                    opponent_envelope[1],
                )
            )
            counter_hit_offset = (opponent_y - counter_target) / (half_paddle + radius)
            counter_vx, counter_vy = bounce_velocity(
                outgoing_vx,
                outgoing_vy,
                counter_hit_offset,
                -direction,
                0.0,
                other_max_speed,
                c.ball_accel_per_hit,
                c.base_ball_speed * env.ball_speed_multiplier * c.ball_max_speed_mult,
                c.max_bounce_angle,
                c.paddle_spin_angle,
                c.incoming_tangent_retention,
            )
            return_y, return_time = predict_intercept(
                other_plane,
                opponent_y,
                counter_vx,
                counter_vy,
                own_plane,
                wall_minimum,
                wall_maximum,
            )
            if not np.isfinite(return_time):
                continue
            defensive_envelope = reachable_envelope(
                contact_y,
                contact_velocity,
                return_time,
                minimum,
                maximum,
                own_max_speed,
                own_acceleration,
                own_deceleration,
            )
            defensive_miss = max(
                defensive_miss,
                _outside_distance(
                    return_y,
                    defensive_envelope[0],
                    defensive_envelope[1],
                    half_paddle + radius,
                ),
            )

        score = (
            10.0 * opponent_miss / c.screen_height
            - time_penalty * opponent_time
            - 12.0 * defensive_miss / c.screen_height
            - 0.05 * abs(contact_y - position) / c.screen_height
            - 0.02 * abs(offset)
        )
        candidate = ShotPlan(
            target_y=target_y,
            intercept_y=intercept_y,
            paddle_velocity=contact_velocity,
            opponent_arrival_y=opponent_y,
            opponent_miss_margin=opponent_miss,
            defensive_miss_margin=defensive_miss,
            score=score,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    return best


class ShotPlanner:
    """Cache one shot intent per incoming trajectory and paddle."""

    def __init__(self, time_penalty: float = 0.0):
        self._plans = {}
        self.time_penalty = time_penalty

    def reset(self):
        self._plans.clear()

    def action(self, env, paddle: str = "player") -> int:
        is_player = paddle == "player"
        incoming = (env.ball_vx > 0) == is_player
        c = env.config
        if not incoming:
            self._plans.pop(paddle, None)
            target = c.screen_height / 2
        else:
            own_plane = _state(env, paddle)[2]
            current_intercept, _ = predict_intercept(
                env.ball_x,
                env.ball_y,
                env.ball_vx,
                env.ball_vy,
                own_plane,
                c.offset + c.ball_size / 2,
                c.screen_height - c.offset - c.ball_size / 2,
            )
            plan = self._plans.get(paddle)
            if plan is None or abs(plan.intercept_y - current_intercept) > 1.0:
                plan = plan_shot(env, paddle, self.time_penalty)
                self._plans[paddle] = plan
            target = plan.target_y if plan is not None else current_intercept

        position = env.player_y if is_player else env.opponent_y
        velocity = env._player_vy if is_player else env._opponent_vy
        direction = paddle_tracking_direction(
            position,
            velocity,
            target,
            c.paddle_deceleration,
            dead_zone=1.0,
        )
        return 0 if direction == 0 else (2 if direction > 0 else 1)
