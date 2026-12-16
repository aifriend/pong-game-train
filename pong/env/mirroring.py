"""Observation transformations for playing the same policy on either side."""

import numpy as np

from pong.game.physics import predict_intercept


def build_mirrored_observation(env) -> np.ndarray:
    """Return the right-player observation mirrored for the left paddle."""
    c = env.config
    max_speed = c.base_ball_speed * c.ball_max_speed_mult
    ball_x_norm = 1.0 - env.ball_x / c.screen_width
    ball_y_norm = env.ball_y / c.screen_height
    ball_vx_norm = np.clip(-env.ball_vx / max_speed, -1.0, 1.0)
    ball_vy_norm = np.clip(env.ball_vy / max_speed, -1.0, 1.0)
    model_paddle_norm = env.opponent_y / c.screen_height
    other_paddle_norm = env.player_y / c.screen_height

    dx = env.ball_x - env.opponent_x
    dy = env.ball_y - env.opponent_y
    max_dist = np.sqrt(c.screen_width**2 + c.screen_height**2)
    dist_norm = np.clip(np.sqrt(dx**2 + dy**2) / max_dist, 0.0, 1.0)
    obs = [
        ball_x_norm,
        ball_y_norm,
        ball_vx_norm,
        ball_vy_norm,
        model_paddle_norm,
        other_paddle_norm,
        dist_norm,
        env.opponent_score / c.max_score,
        env.player_score / c.max_score,
    ]
    for feature in c.obs_features:
        if feature == "paddle_velocity":
            value = np.clip(env._opponent_vy / c.base_paddle_speed, -1.0, 1.0)
        elif feature == "opponent_velocity":
            value = np.clip(env._player_vy / c.base_paddle_speed, -1.0, 1.0)
        elif feature == "intercept_y":
            if env.ball_vx >= -0.1:
                predicted_y = env.ball_y
            else:
                target_x = env.opponent_x + c.paddle_width / 2 + c.ball_size / 2
                predicted_y, _ = predict_intercept(
                    env.ball_x,
                    env.ball_y,
                    env.ball_vx,
                    env.ball_vy,
                    target_x,
                    c.offset + c.ball_size / 2,
                    c.screen_height - c.offset - c.ball_size / 2,
                )
            value = np.clip(predicted_y / c.screen_height, 0.0, 1.0)
        elif feature == "time_to_intercept":
            if env.ball_vx >= -0.1 or env.ball_speed_multiplier <= 0.0:
                value = 0.0
            else:
                target_x = env.opponent_x + c.paddle_width / 2 + c.ball_size / 2
                _, arrival_time = predict_intercept(
                    env.ball_x,
                    env.ball_y,
                    env.ball_vx,
                    env.ball_vy,
                    target_x,
                    c.offset + c.ball_size / 2,
                    c.screen_height - c.offset - c.ball_size / 2,
                )
                max_flight_time = c.screen_width / (
                    c.base_ball_speed * env.ball_speed_multiplier
                )
                value = np.clip(arrival_time / max_flight_time, 0.0, 1.0)
        elif feature == "relative_offset":
            value = np.clip((env.opponent_y - env.ball_y) / c.screen_height, -1.0, 1.0)
        else:
            raise ValueError(f"Unknown observation feature: {feature}")
        obs.append(float(value))
    return np.asarray(obs, dtype=np.float32)
