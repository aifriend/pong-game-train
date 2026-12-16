"""Player-controlled paddle with momentum-based movement."""

from typing import Tuple

from .block import Block
from .physics import advance_paddle
from ..constants import (
    FPS,
    PLAYER_ACCELERATION,
    PLAYER_DECELERATION,
    PLAYER_MAX_SPEED,
)


class Player(Block):
    """Player-controlled paddle."""

    def __init__(
        self,
        path: str,
        screen_size: Tuple[int, int],
        offset: int,
        x_pos: int,
        y_pos: int,
        speed: float,
        acceleration: float = PLAYER_ACCELERATION,
        deceleration: float = PLAYER_DECELERATION,
        max_speed: float = PLAYER_MAX_SPEED,
    ):
        super().__init__(path, x_pos, y_pos)
        self.screen_width, self.screen_height = screen_size
        self.offset = offset
        self.speed = speed
        self.acceleration = acceleration
        self.deceleration = deceleration
        self.max_speed = max_speed
        self.velocity = 0.0
        self.input_direction = 0
        self.movement = 0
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

    def _is_at_boundary(self) -> Tuple[bool, bool]:
        """Check if paddle is at top or bottom boundary."""
        half_height = self.rect.height / 2
        return (
            self._y <= self.offset + half_height,
            self._y >= self.screen_height - self.offset - half_height,
        )

    def update(self, ball_group, dt: float = 1.0 / FPS) -> None:
        """Update position using acceleration, braking, and subpixel motion."""
        half_height = self.rect.height / 2
        self._y, self.velocity = advance_paddle(
            self._y,
            self.velocity,
            self.input_direction,
            self.offset + half_height,
            self.screen_height - self.offset - half_height,
            self.max_speed,
            self.acceleration,
            self.deceleration,
            dt,
        )
        self.rect.centery = round(self._y)
