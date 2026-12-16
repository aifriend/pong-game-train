"""League and human-like opponent variation built on the headless environment."""

from typing import Optional

from pong.env.mirroring import build_mirrored_observation
from pong.env.pong_headless import OpponentType, PongHeadlessEnv


class LeagueEnv(PongHeadlessEnv):
    """Sample scripted opponents and frozen learned players between episodes."""

    def __init__(
        self,
        players: Optional[dict] = None,
        scripted_opponents: Optional[list] = None,
        humanlike: bool = False,
        league_seed: int = 0,
        **kwargs,
    ):
        self.league_players = dict(players or {})
        self.scripted_opponents = list(
            scripted_opponents
            if scripted_opponents is not None
            else [
                OpponentType.SLOW_AI,
                OpponentType.BEGINNER_AI,
                OpponentType.MEDIUM_AI,
                OpponentType.NORMAL_AI,
                OpponentType.REACTIVE_AI,
                OpponentType.MASTER_AI,
                OpponentType.EXPERT_AI,
            ]
        )
        if not self.league_players and not self.scripted_opponents:
            raise ValueError("LeagueEnv requires at least one opponent")
        self.humanlike = humanlike
        self._league_rng = None
        self._active_player = None
        super().__init__(agent_controlled_opponent=False, **kwargs)
        import numpy as np

        self._league_rng = np.random.default_rng(league_seed)
        for name, player in self.league_players.items():
            if name != "planner" and not hasattr(player, "predict"):
                raise TypeError(f"League player {name!r} has no predict method")

    def add_league_player(self, name: str, player):
        if name != "planner" and not hasattr(player, "predict"):
            raise TypeError(f"League player {name!r} has no predict method")
        self.league_players[name] = player

    def reset(self, *, seed=None, options=None):
        choices = list(self.league_players) + self.scripted_opponents
        choice_index = int(self._league_rng.integers(len(choices)))
        selected = choices[choice_index]
        if isinstance(selected, str):
            self._active_player = selected
            self.opponent_type = OpponentType.AGENT
            self.agent_controlled_opponent = True
        else:
            self._active_player = None
            self.opponent_type = selected
            self.agent_controlled_opponent = False
            if self.humanlike and selected == OpponentType.MASTER_AI:
                self.config.master_reaction_delay_steps = int(
                    self._league_rng.integers(5, 13)
                )
                self.config.master_prediction_error = float(
                    self._league_rng.uniform(10.0, 40.0)
                )
                self.config.master_speed_multiplier = float(
                    self._league_rng.uniform(0.70, 0.95)
                )
        return super().reset(seed=seed, options=options)

    def step(self, action: int):
        if self._active_player == "planner":
            opponent_action = self.planned_action("opponent")
            self.set_opponent_action(opponent_action)
        elif self._active_player is not None:
            player = self.league_players[self._active_player]
            opponent_obs = build_mirrored_observation(self)
            opponent_action, _ = player.predict(opponent_obs, deterministic=True)
            self.set_opponent_action(int(opponent_action))
        result = super().step(action)
        result[-1]["league_opponent"] = self._active_player or self.opponent_type.value
        return result
