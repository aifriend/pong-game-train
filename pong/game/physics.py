"""Shared, frame-independent Pong trajectory and rebound calculations."""

import math
from typing import Tuple


def reflect_position(value: float, minimum: float, maximum: float) -> float:
    """Reflect a position between two walls without iterative clamping."""
    if minimum >= maximum:
        return minimum
    period = 2.0 * (maximum - minimum)
    reflected = (value - minimum) % period
    if reflected > maximum - minimum:
        reflected = period - reflected
    return minimum + reflected


def predict_intercept(
    ball_x: float,
    ball_y: float,
    ball_vx: float,
    ball_vy: float,
    target_x: float,
    min_y: float,
    max_y: float,
) -> Tuple[float, float]:
    """Return the wall-reflected y position and time at a vertical plane."""
    if abs(ball_vx) < 1e-9:
        return ball_y, math.inf
    time_to_plane = (target_x - ball_x) / ball_vx
    if time_to_plane < 0:
        return ball_y, math.inf
    unbounded_y = ball_y + ball_vy * time_to_plane
    return reflect_position(unbounded_y, min_y, max_y), time_to_plane


def advance_paddle(
    position: float,
    velocity: float,
    direction: int,
    minimum: float,
    maximum: float,
    max_speed: float,
    acceleration: float,
    deceleration: float,
    dt: float,
) -> Tuple[float, float]:
    """Advance one paddle with acceleration, braking, and boundary contact."""
    if dt <= 0.0:
        return position, velocity

    direction = max(-1, min(1, direction))
    target_velocity = direction * max_speed
    if direction == 0 or velocity * direction < 0.0:
        rate = deceleration
    else:
        rate = acceleration

    change = rate * dt
    if velocity < target_velocity:
        next_velocity = min(velocity + change, target_velocity)
    else:
        next_velocity = max(velocity - change, target_velocity)

    next_position = position + next_velocity * dt
    if next_position < minimum:
        next_position = minimum
        if next_velocity < 0.0:
            next_velocity = 0.0
    elif next_position > maximum:
        next_position = maximum
        if next_velocity > 0.0:
            next_velocity = 0.0
    return next_position, next_velocity


def paddle_tracking_direction(
    position: float,
    velocity: float,
    target: float,
    deceleration: float,
    dead_zone: float = 0.0,
) -> int:
    """Choose an input that reaches the target without momentum overshoot."""
    difference = target - position
    if abs(difference) <= dead_zone:
        if velocity * difference < 0.0:
            return 1 if difference > 0.0 else -1
        return 0
    if velocity * difference > 0.0:
        stopping_distance = velocity * velocity / (2.0 * deceleration)
        if stopping_distance >= abs(difference):
            return 0
    return 1 if difference > 0.0 else -1


def bounce_velocity(
    ball_vx: float,
    ball_vy: float,
    hit_offset: float,
    direction: int,
    paddle_velocity: float,
    max_paddle_speed: float,
    acceleration: float,
    max_speed: float,
    max_bounce_angle: float,
    paddle_spin_angle: float,
    incoming_tangent_retention: float = 0.25,
) -> Tuple[float, float]:
    """Return a rebound combining incoming momentum, contact, and paddle spin."""
    speed = min(
        math.hypot(ball_vx, ball_vy) * (1.0 + acceleration),
        max_speed,
    )
    offset = max(-1.0, min(1.0, hit_offset))
    spin = max(-1.0, min(1.0, paddle_velocity / max_paddle_speed))
    normal_speed = abs(ball_vx)
    contact_tangent = normal_speed * math.tan(math.radians(offset * max_bounce_angle))
    spin_tangent = normal_speed * math.tan(math.radians(spin * paddle_spin_angle))
    tangent = incoming_tangent_retention * ball_vy + contact_tangent + spin_tangent
    angle = math.degrees(math.atan2(tangent, normal_speed))
    angle = max(-75.0, min(75.0, angle))
    radians = math.radians(angle)
    return direction * speed * math.cos(radians), speed * math.sin(radians)
