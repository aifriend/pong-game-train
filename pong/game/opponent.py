"""Predictive AI-controlled opponent paddle."""

from typing import Tuple

from .block import Block
from .physics import advance_paddle, paddle_tracking_direction, predict_intercept
from ..constants import (
    FPS,
    PLAYER_ACCELERATION,
    PLAYER_DECELERATION,
    PLAYER_MAX_SPEED,
)


class Opponent(Block):
    """AI opponent with tracking, prediction, and expert shot placement."""

    DIFFICULTIES = {
        "slow": (0.40, 35.0),
        "beginner": (0.55, 28.0),
        "medium": (0.65, 22.0),
        "normal": (0.70, 20.0),
        "reactive": (0.70, 18.0),
        "expert": (1.0, 1.0),
    }

    def __init__(
        self,
        path: str,
        screen_size: Tuple[int, int],
        offset: int,
        x_pos: int,
        y_pos: int,
        speed: float,
        manual_control: bool = False,
        difficulty: str = "expert",
    ):
        super().__init__(path, x_pos, y_pos)
        if difficulty not in self.DIFFICULTIES:
            raise ValueError(f"Unknown opponent difficulty: {difficulty}")
        self.screen_width, self.screen_height = screen_size
        self.offset = offset
        speed_multiplier, self.dead_zone = self.DIFFICULTIES[difficulty]
        self.difficulty = difficulty
        self.speed = PLAYER_MAX_SPEED * speed_multiplier
        self.acceleration = PLAYER_ACCELERATION * speed_multiplier
        self.deceleration = PLAYER_DECELERATION * speed_multiplier
        self.movement = 0
        self.velocity = 0.0
        self.manual_control = manual_control
        self._y = float(self.rect.centery)

    def screen_constrain(self) -> None:
        """Keep the paddle within screen bounds and stop inward boundary motion."""
        half_height = self.rect.height / 2
        minimum = self.offset + half_height
        maximum = self.screen_height - self.offset - half_height
        constrained = max(minimum, min(maximum, self._y))
        if (constrained == minimum and self.velocity < 0) or (
            constrained == maximum and self.velocity > 0
        ):
            self.velocity = 0.0
        self._y = constrained
        self.rect.centery = round(self._y)

    def _target_y(self, ball) -> float:
        if ball.speed_x >= 0:
            return self.screen_height / 2

        predict = self.difficulty in ("reactive", "expert")
        if self.difficulty == "reactive":
            predict = ball.rect.centerx < self.screen_width * 0.30
        if not predict:
            return float(ball.rect.centery)

        target_x = self.rect.right + ball.rect.width / 2
        target_y, _ = predict_intercept(
            ball.rect.centerx,
            ball.rect.centery,
            ball.speed_x,
            ball.speed_y,
            target_x,
            self.offset + ball.rect.height / 2,
            self.screen_height - self.offset - ball.rect.height / 2,
        )
        if self.difficulty == "expert":
            other_paddle = next(
                (paddle for paddle in ball.paddles if paddle is not self), None
            )
            other_y = (
                other_paddle.rect.centery
                if other_paddle is not None
                else self.screen_height / 2
            )
            contact_offset = 0.85 if other_y < self.screen_height / 2 else -0.85
            target_y -= contact_offset * self.rect.height / 2
        return target_y

    def update(self, ball_group, dt: float = 1.0 / FPS) -> None:
        """Move toward the target with the same momentum model as the player."""
        if self.manual_control:
            direction = max(-1, min(1, self.movement))
        else:
            ball = ball_group.sprite
            direction = paddle_tracking_direction(
                self._y,
                self.velocity,
                self._target_y(ball),
                self.deceleration,
                self.dead_zone,
            )

        half_height = self.rect.height / 2
        self._y, self.velocity = advance_paddle(
            self._y,
            self.velocity,
            direction,
            self.offset + half_height,
            self.screen_height - self.offset - half_height,
            self.speed,
            self.acceleration,
            self.deceleration,
            dt,
        )
        self.rect.centery = round(self._y)
